#!/usr/bin/env python3
"""Offline parameter and mechanism proposal contracts for HetKin ML."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .features import coerce_finite_float
from .schema import (
    ML_MLIP_BUNDLE_SCHEMA_VERSION,
    ML_PARAMETER_PROPOSAL_SCHEMA_VERSION,
    MLIPBundle,
    mlip_bundle_from_mapping,
)

if TYPE_CHECKING:
    from hetkin.schema.parameters import ParameterValue
    from hetkin.schema.thermo import ParameterSet


def _is_mlip_payload(payload: Mapping[str, object]) -> bool:
    return (
        "origin" in payload
        or payload.get("kind") == "hetkin_ml_mlip_bundle"
        or payload.get("schema_version") == ML_MLIP_BUNDLE_SCHEMA_VERSION
    )


def build_parameter_proposal(
    features: Mapping[str, object],
    *,
    proposal_id: str = "parameter_proposal_v1",
    model_id: str = "offline_structure_to_parameter_adapter",
    validation_status: str = "provisional",
) -> dict[str, Any]:
    """Build an offline thermo/barrier proposal artifact.

    The proposal is intentionally not a ``ParameterSet`` and cannot silently
    enter the runtime chain. It is a review artifact with uncertainty and domain
    diagnostics attached.
    """

    if _is_mlip_payload(features):
        return build_mlip_parameter_proposal(
            features,
            proposal_id=proposal_id,
            model_id=model_id,
            validation_status=validation_status,
        )
    numeric_features = _numeric_mapping(features.get("features", features))
    descriptor = float(
        numeric_features.get("descriptor.dE", numeric_features.get("descriptor", 0.0))
    )
    patch = {
        "species_thermo": {
            "CO*": {
                "formation_energy_ev_delta": round(0.05 * descriptor, 8),
                "source": "ml_parameter_proposal",
            }
        },
        "reaction_kinetics": {
            "CO_adsorption": {
                "activation_energy_ev_delta": round(0.02 * descriptor, 8),
                "source": "ml_parameter_proposal",
            }
        },
    }
    uncertainty = {
        "species_thermo.CO*": abs(descriptor) * 0.05 + 0.05,
        "reaction_kinetics.CO_adsorption": abs(descriptor) * 0.02 + 0.02,
    }
    domain_score = min(2.0, abs(descriptor))
    warnings = []
    if domain_score > 1.0:
        warnings.append("domain_score_above_validated_range")
    return {
        "kind": "hetkin_ml_parameter_proposal",
        "schema_version": ML_PARAMETER_PROPOSAL_SCHEMA_VERSION,
        "proposal_id": proposal_id,
        "model_id": model_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "proposal_status": "review-required",
        "validation_status": validation_status,
        "source_kind": "offline_gnn_or_descriptor_adapter_contract",
        "features_hash": _hash_payload(numeric_features),
        "domain_score": domain_score,
        "uncertainty": uncertainty,
        "warnings": warnings,
        "parameter_set_patch": patch,
        "runtime_integration": {
            "allowed_by_default": False,
            "requires_validator_pass": True,
            "requires_explicit_accept_flag": "--accept-validated-proposal",
        },
        "boundary": (
            "Offline proposal only: this artifact does not modify a canonical ParameterSet, "
            "does not replace hetkin run, and is not catalyst-ranking evidence."
        ),
    }


def _truncated_or_normal_prior(
    *,
    mean: float,
    std: float,
    bounds: tuple[float | None, float | None] | None,
) -> dict[str, object]:
    kind = "truncated_normal" if bounds is not None else "normal"
    return {
        "kind": kind,
        "parameters": {
            "mean": round(float(mean), 8),
            "standard_deviation": round(max(float(std), 1.0e-6), 8),
        },
    }


def _group_species_entries(bundle: MLIPBundle) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    for entry in bundle.species:
        grouped.setdefault(entry.species, []).append(entry)
    return grouped


def build_mlip_parameter_proposal(
    bundle_or_payload: MLIPBundle | Mapping[str, object],
    *,
    proposal_id: str = "mlip_parameter_proposal_v1",
    model_id: str | None = None,
    validation_status: str = "provisional",
    baseline_uncertainty: float = 0.05,
    max_uncertainty: float = 0.50,
    max_ood_score: float = 3.0,
    base_path: Path | None = None,
) -> dict[str, Any]:
    """Convert an offline :class:`MLIPBundle` (DPA-4/UMA/MACE/EquiformerV2) into a guarded proposal.

    Generates both:
    - ``parameter_set_patch`` (species thermo, H-bond, reaction kinetics, double-layer Stark), and
    - ``inference_priors`` (ready-to-review Bayesian prior specifications from ensemble stds),
    while enforcing offline review-only safety contracts before canonical runtime use.
    """
    from .providers import latent_ood_score

    if isinstance(bundle_or_payload, MLIPBundle):
        bundle = bundle_or_payload
        raw_payload: Mapping[str, object] = {"bundle_id": bundle.bundle_id}
    elif isinstance(bundle_or_payload, Mapping):
        bundle = mlip_bundle_from_mapping(bundle_or_payload, base_path=base_path)
        raw_payload = bundle_or_payload
    else:
        raise TypeError("bundle_or_payload must be an MLIPBundle or mapping")

    if baseline_uncertainty < 0.0:
        raise ValueError("baseline_uncertainty must be >= 0")
    if max_uncertainty <= 0.0 or max_ood_score <= 0.0:
        raise ValueError("max_uncertainty and max_ood_score must be > 0")

    effective_model_id = model_id or f"mlip_{bundle.origin.engine}" + (
        f"_{bundle.origin.head}" if bundle.origin.head else ""
    )
    ref_stats = bundle.latent_reference_stats
    ref_mean = ref_stats.get("mean")
    ref_std = ref_stats.get("std")
    ref_cov_inv = ref_stats.get("cov_inv")

    def _entry_ood(explicit_ood: float | None, vec: tuple[float, ...]) -> float:
        if explicit_ood is not None:
            return float(explicit_ood)
        if vec and isinstance(ref_mean, Sequence) and not isinstance(ref_mean, (str, bytes)):
            ood_val, _ = latent_ood_score(
                vec,
                reference_mean=cast(Sequence[float], ref_mean),
                reference_std=(
                    cast(Sequence[float], ref_std)
                    if isinstance(ref_std, Sequence) and not isinstance(ref_std, (str, bytes))
                    else None
                ),
                cov_inv=(
                    cast(Sequence[Sequence[float]], ref_cov_inv)
                    if isinstance(ref_cov_inv, Sequence)
                    and not isinstance(ref_cov_inv, (str, bytes))
                    else None
                ),
            )
            return float(ood_val)
        return 0.0

    warnings: list[str] = []
    uncertainty_map: dict[str, float] = {}
    ood_scores: dict[str, float] = {}
    species_patch: dict[str, dict[str, object]] = {}
    hbond_patch: dict[str, dict[str, object]] = {}
    reaction_patch: dict[str, dict[str, object]] = {}
    double_layer_patch: dict[str, dict[str, object]] = {}
    electrochem_stark_ts_patch: dict[str, dict[str, object]] = {}
    electrochem_patch: dict[str, dict[str, object]] = {}
    species_priors: dict[str, dict[str, object]] = {}
    reaction_priors: dict[str, dict[str, object]] = {}
    site_catalog: dict[str, list[dict[str, object]]] = {}

    # Seed any declared gas references not explicitly present in surface species entries.
    surface_names = {entry.species for entry in bundle.species}
    for gas_name, gas_energy in sorted(bundle.gas_references_ev.items()):
        if gas_name in surface_names:
            continue
        gas_std = round(max(float(baseline_uncertainty), 1.0e-4), 8)
        species_patch[gas_name] = {
            "formation_energy_ev": round(float(gas_energy), 8),
            "source": "mlip_gas_reference",
        }
        uncertainty_map[f"species_thermo.{gas_name}"] = gas_std
        species_priors[f"dG__{gas_name}"] = {
            "value": round(float(gas_energy), 8),
            "unit": "eV",
            "uncertainty": gas_std,
            "distribution": _truncated_or_normal_prior(
                mean=float(gas_energy), std=gas_std, bounds=None
            ),
            "source_kind": "ml",
            "source_id": f"mlip:{bundle.origin.engine}:{bundle.bundle_id}",
            "provenance": {
                "engine": bundle.origin.engine,
                "functional_ref": bundle.origin.functional_ref,
                "role": "gas_reference",
            },
            "options": {"field": "formation_energy_ev", "species": gas_name},
        }

    grouped_species = _group_species_entries(bundle)
    for sp_name, entries in sorted(grouped_species.items()):
        raw_weights = [max(0.0, float(item.site_weight)) for item in entries]
        weight_sum = sum(raw_weights)
        norm_weights = (
            [w / weight_sum for w in raw_weights]
            if weight_sum > 0.0
            else [1.0 / len(entries)] * len(entries)
        )
        ads_mean = sum(
            w * item.adsorption_energy_ev for w, item in zip(norm_weights, entries, strict=True)
        )
        zpe_mean = sum(
            w * item.zpe_ts_correction_ev for w, item in zip(norm_weights, entries, strict=True)
        )
        hbond_mean = sum(
            w * item.hbond_correction_ev for w, item in zip(norm_weights, entries, strict=True)
        )
        total_energy = ads_mean + zpe_mean
        within_var = sum(
            w * (float(item.ensemble_std_ev) ** 2)
            for w, item in zip(norm_weights, entries, strict=True)
        )
        site_var = sum(
            w * ((item.adsorption_energy_ev - ads_mean) ** 2)
            for w, item in zip(norm_weights, entries, strict=True)
        )
        combined_std = math.sqrt(within_var + site_var + float(baseline_uncertainty) ** 2)
        sp_ood = max(_entry_ood(item.ood_score, item.latent_embedding) for item in entries)

        site_rows = [
            {
                "site_id": item.site_id,
                "site_weight": round(w, 8),
                "adsorption_energy_ev": round(item.adsorption_energy_ev, 8),
                "zpe_ts_correction_ev": round(item.zpe_ts_correction_ev, 8),
                "hbond_correction_ev": round(item.hbond_correction_ev, 8),
                "ensemble_std_ev": round(item.ensemble_std_ev, 8),
                "composition": dict(item.composition),
            }
            for w, item in zip(norm_weights, entries, strict=True)
        ]
        site_catalog[sp_name] = site_rows

        species_patch[sp_name] = {
            "formation_energy_ev": round(total_energy, 8),
            "adsorption_energy_ev": round(ads_mean, 8),
            "zpe_ts_correction_ev": round(zpe_mean, 8),
            "hbond_correction_ev": round(hbond_mean, 8),
            "n_sites": len(entries),
            "source": f"mlip:{bundle.origin.engine}",
        }
        if abs(hbond_mean) > 1.0e-12:
            hbond_patch[sp_name] = {
                "species": sp_name,
                "correction_ev": round(hbond_mean, 8),
                "source": f"mlip:{bundle.origin.engine}",
            }

        unc_key = f"species_thermo.{sp_name}"
        uncertainty_map[unc_key] = round(combined_std, 8)
        ood_scores[unc_key] = round(sp_ood, 8)
        if combined_std > max_uncertainty:
            warnings.append(f"uncertainty_above_limit:{unc_key}:{combined_std:.4f}")
        if sp_ood > max_ood_score:
            warnings.append(f"ood_score_above_limit:{unc_key}:{sp_ood:.4f}")

        half_width = max(5.0 * combined_std, 0.25)
        bounds: tuple[float, float] = (
            round(total_energy - half_width, 8),
            round(total_energy + half_width, 8),
        )
        species_priors[f"dG__{sp_name}"] = {
            "value": round(total_energy, 8),
            "unit": "eV",
            "uncertainty": round(combined_std, 8),
            "bounds": list(bounds),
            "distribution": _truncated_or_normal_prior(
                mean=total_energy, std=combined_std, bounds=bounds
            ),
            "source_kind": "ml",
            "source_id": f"mlip:{bundle.origin.engine}:{bundle.bundle_id}",
            "provenance": {
                "engine": bundle.origin.engine,
                "head": bundle.origin.head,
                "task_name": bundle.origin.task_name,
                "functional_ref": bundle.origin.functional_ref,
                "ensemble_size": bundle.origin.ensemble_size,
                "ood_score": round(sp_ood, 6),
                "n_sites": len(entries),
            },
            "options": {"field": "formation_energy_ev", "species": sp_name},
        }

    for rxn in sorted(bundle.reactions, key=lambda item: item.reaction):
        rxn_std = math.sqrt(float(rxn.ensemble_std_ev) ** 2 + float(baseline_uncertainty) ** 2)
        rxn_ood = _entry_ood(rxn.ood_score, rxn.ts_latent_embedding)
        rxn_dict: dict[str, object] = {
            "barrier_ev": round(rxn.barrier_ev, 8),
            "prefactor": float(rxn.prefactor if rxn.prefactor is not None else 1.0e13),
            "method": rxn.method,
            "source": f"mlip:{bundle.origin.engine}",
        }
        if rxn.reverse_barrier_ev is not None:
            rxn_dict["reverse_barrier_ev"] = round(rxn.reverse_barrier_ev, 8)
        if rxn.reorganization_energy_ev is not None:
            rxn_dict["reorganization_energy_ev"] = round(rxn.reorganization_energy_ev, 8)
        reaction_patch[rxn.reaction] = rxn_dict

        unc_key = f"reaction_kinetics.{rxn.reaction}"
        uncertainty_map[unc_key] = round(rxn_std, 8)
        ood_scores[unc_key] = round(rxn_ood, 8)
        if rxn_std > max_uncertainty:
            warnings.append(f"uncertainty_above_limit:{unc_key}:{rxn_std:.4f}")
        if rxn_ood > max_ood_score:
            warnings.append(f"ood_score_above_limit:{unc_key}:{rxn_ood:.4f}")

        half_width = max(5.0 * rxn_std, 0.25)
        ea_bounds: tuple[float, float] = (
            round(rxn.barrier_ev - half_width, 8),
            round(rxn.barrier_ev + half_width, 8),
        )
        rxn_prov: dict[str, object] = {
            "engine": bundle.origin.engine,
            "head": bundle.origin.head,
            "functional_ref": bundle.origin.functional_ref,
            "method": rxn.method,
            "ensemble_size": bundle.origin.ensemble_size,
            "ood_score": round(rxn_ood, 6),
        }
        reaction_priors[f"ea__{rxn.reaction}"] = {
            "value": round(rxn.barrier_ev, 8),
            "unit": "eV",
            "uncertainty": round(rxn_std, 8),
            "bounds": list(ea_bounds),
            "distribution": _truncated_or_normal_prior(
                mean=rxn.barrier_ev, std=rxn_std, bounds=ea_bounds
            ),
            "source_kind": "ml",
            "source_id": f"mlip:{bundle.origin.engine}:{bundle.bundle_id}",
            "provenance": dict(rxn_prov),
            "options": {"field": "base_activation_energy", "reaction": rxn.reaction},
        }
        if rxn.reverse_barrier_ev is not None:
            rev_val = float(rxn.reverse_barrier_ev)
            rev_bounds: tuple[float, float] = (
                round(rev_val - half_width, 8),
                round(rev_val + half_width, 8),
            )
            reaction_priors[f"ea_rev__{rxn.reaction}"] = {
                "value": round(rev_val, 8),
                "unit": "eV",
                "uncertainty": round(rxn_std, 8),
                "bounds": list(rev_bounds),
                "distribution": _truncated_or_normal_prior(
                    mean=rev_val, std=rxn_std, bounds=rev_bounds
                ),
                "source_kind": "ml",
                "source_id": f"mlip:{bundle.origin.engine}:{bundle.bundle_id}",
                "provenance": dict(rxn_prov),
                "options": {"field": "reverse_activation_energy", "reaction": rxn.reaction},
            }
        if rxn.reorganization_energy_ev is not None:
            lam_val = float(rxn.reorganization_energy_ev)
            lam_std = max(rxn_std, 0.05)
            lam_bounds: tuple[float, float] = (
                round(max(0.05, lam_val - max(4.0 * lam_std, 0.3)), 8),
                round(lam_val + max(4.0 * lam_std, 0.3), 8),
            )
            reaction_priors[f"lambda__{rxn.reaction}"] = {
                "value": round(lam_val, 8),
                "unit": "eV",
                "uncertainty": round(lam_std, 8),
                "bounds": list(lam_bounds),
                "distribution": _truncated_or_normal_prior(
                    mean=lam_val, std=lam_std, bounds=lam_bounds
                ),
                "source_kind": "ml",
                "source_id": f"mlip:{bundle.origin.engine}:{bundle.bundle_id}",
                "provenance": dict(rxn_prov),
                "options": {"field": "reorganization_energy_ev", "reaction": rxn.reaction},
            }

        raw_ne = rxn.metadata.get("electrons_transferred")
        if raw_ne is not None and not isinstance(raw_ne, bool):
            ne_int = int(cast(Any, raw_ne))
            if ne_int != 0:
                ec_entry: dict[str, object] = {
                    "reaction": rxn.reaction,
                    "electrons_transferred": ne_int,
                    "symmetry_factor": float(cast(Any, rxn.metadata.get("symmetry_factor", 0.5))),
                }
                if rxn.reorganization_energy_ev is not None:
                    ec_entry["kinetics_model"] = str(rxn.metadata.get("kinetics_model", "marcus"))
                    ec_entry["reorganization_energy_ev"] = round(
                        float(rxn.reorganization_energy_ev), 8
                    )
                electrochem_patch[rxn.reaction] = ec_entry

    if bundle.field_responses:
        from hetkin.scaling.descriptors import fit_double_layer_stark_from_fields

        for f_entry in bundle.field_responses:
            stark_fit = fit_double_layer_stark_from_fields(
                f_entry.fields_v_per_angstrom,
                f_entry.energies_ev,
                target=f_entry.target,
                target_kind=cast(Any, f_entry.target_kind),
                pzc_v=f_entry.pzc_v,
                double_layer_thickness_angstrom=f_entry.double_layer_thickness_angstrom,
            )
            if f_entry.target_kind == "species":
                double_layer_patch[f_entry.target] = {
                    "species": f_entry.target,
                    "dipole_debye": round(stark_fit.dipole_debye, 8),
                    "polarizability_debye_per_v": round(stark_fit.polarizability_debye_per_v, 8),
                    "pzc_v": round(stark_fit.pzc_v, 8),
                    "double_layer_thickness_angstrom": round(
                        stark_fit.double_layer_thickness_angstrom, 8
                    ),
                    "fit_rmse_ev": round(stark_fit.rmse_ev, 8),
                    "source": f"mlip:{bundle.origin.engine}",
                }
            else:
                ts_patch: dict[str, object] = dict(stark_fit.to_electrochem_patch())
                ts_patch["fit_rmse_ev"] = round(stark_fit.rmse_ev, 8)
                electrochem_stark_ts_patch[f_entry.target] = ts_patch
                if f_entry.target in electrochem_patch:
                    electrochem_patch[f_entry.target].update(stark_fit.to_electrochem_patch())

    coads_summary: dict[str, object] | None = None
    if len(bundle.coadsorption_samples) >= 2:
        from hetkin.scaling.descriptors import fit_coadsorption_coverage_interaction

        coads_species = sorted(
            {
                *(sp for s in bundle.coadsorption_samples for sp in s.coverages),
                *(sp for s in bundle.coadsorption_samples for sp in s.differential_shifts_ev),
            }
        )
        if coads_species:
            try:
                cov_fit = fit_coadsorption_coverage_interaction(
                    bundle.coadsorption_samples,
                    species_names=coads_species,
                    model_kind="linear",
                )
                coads_summary = {
                    "model_kind": cov_fit.model_kind,
                    "species_names": list(cov_fit.species_names),
                    "interaction_matrix": [
                        [round(float(val), 8) for val in row]
                        for row in cov_fit.interaction_matrix.tolist()
                    ],
                    "rmse_ev": round(cov_fit.rmse_ev, 8),
                    "r_squared": round(cov_fit.r_squared, 8),
                    "n_samples": cov_fit.n_samples,
                }
            except ValueError as exc:
                warnings.append(f"coadsorption_fit_skipped:{exc}")

    if not uncertainty_map:
        uncertainty_map["mlip_bundle.baseline"] = round(float(baseline_uncertainty), 8)

    max_ood = max(ood_scores.values()) if ood_scores else 0.0
    domain_score = round(1.0 / (1.0 + max_ood), 8)
    patch: dict[str, object] = {
        "species_thermo": species_patch,
        "reaction_kinetics": reaction_patch,
    }
    if hbond_patch:
        patch["hbond_corrections"] = hbond_patch
    if double_layer_patch:
        patch["double_layer"] = double_layer_patch
    if electrochem_patch:
        patch["electrochem"] = electrochem_patch
    if electrochem_stark_ts_patch:
        patch["electrochem_stark_ts"] = electrochem_stark_ts_patch
    if coads_summary is not None:
        patch["coadsorption_interaction_summary"] = coads_summary

    return {
        "kind": "hetkin_ml_parameter_proposal",
        "schema_version": ML_PARAMETER_PROPOSAL_SCHEMA_VERSION,
        "proposal_id": proposal_id,
        "model_id": effective_model_id,
        "bundle_id": bundle.bundle_id,
        "mlip_origin": {
            "engine": bundle.origin.engine,
            "head": bundle.origin.head,
            "task_name": bundle.origin.task_name,
            "functional_ref": bundle.origin.functional_ref,
            "checkpoint_sha256": bundle.origin.checkpoint_sha256,
            "ensemble_size": bundle.origin.ensemble_size,
            "latent_dim": bundle.origin.latent_dim,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "proposal_status": "review-required",
        "validation_status": validation_status,
        "source_kind": f"offline_mlip_{bundle.origin.engine}",
        "features_hash": _hash_payload(raw_payload),
        "domain_score": domain_score,
        "max_ood_score": round(max_ood, 8),
        "ood_scores": ood_scores,
        "uncertainty": uncertainty_map,
        "warnings": warnings,
        "site_catalog": site_catalog,
        "parameter_set_patch": patch,
        "inference_priors": {
            "reaction_parameters": reaction_priors,
            "species_parameters": species_priors,
            "parameters": dict(reaction_priors),
            "all_parameters": {**species_priors, **reaction_priors},
        },
        "runtime_integration": {
            "allowed_by_default": False,
            "requires_validator_pass": True,
            "requires_explicit_accept_flag": "--accept-validated-proposal",
        },
        "boundary": (
            "Offline MLIP proposal only: this artifact does not modify a canonical ParameterSet, "
            "does not replace hetkin run, and requires explicit review and validation before opt-in."
        ),
    }


def _load_and_verify_proposal(
    proposal_or_path: Mapping[str, object] | str | Path,
    *,
    accept_validated_proposal: bool,
) -> Mapping[str, Any]:
    if not accept_validated_proposal:
        raise PermissionError(
            "Refusing to convert ML parameter proposal into runtime objects without explicit "
            "opt-in accept_validated_proposal=True (--accept-validated-proposal)"
        )
    payload = (
        json.loads(Path(proposal_or_path).read_text(encoding="utf-8"))
        if isinstance(proposal_or_path, (str, Path))
        else dict(proposal_or_path)
    )
    if not isinstance(payload, Mapping):
        raise TypeError("proposal payload must be a mapping")
    report = validate_parameter_proposal(payload)
    if report.get("status") != "passed":
        raise ValueError(f"parameter proposal failed validation checks: {report.get('checks')}")
    return payload


def parameter_set_from_proposal(
    proposal_or_path: Mapping[str, object] | str | Path,
    *,
    name: str | None = None,
    accept_validated_proposal: bool = False,
) -> ParameterSet:
    """Explicit opt-in converter from a validated parameter proposal to a canonical ParameterSet."""
    from hetkin.schema.thermo import (
        DoubleLayerCorrection,
        ElectrochemAdjustment,
        HBondCorrection,
        ParameterSet,
        ReactionKinetics,
        SpeciesThermo,
    )

    payload = _load_and_verify_proposal(
        proposal_or_path, accept_validated_proposal=accept_validated_proposal
    )
    patch = payload.get("parameter_set_patch")
    if not isinstance(patch, Mapping):
        raise TypeError("proposal.parameter_set_patch must be a mapping")

    species_list: list[SpeciesThermo] = []
    raw_sp = patch.get("species_thermo", {})
    if isinstance(raw_sp, Mapping):
        for sp_name, item in raw_sp.items():
            if not isinstance(item, Mapping):
                continue
            raw_e = item.get("formation_energy_ev", item.get("formation_energy_ev_delta"))
            if raw_e is None:
                continue
            species_list.append(
                SpeciesThermo(
                    species=str(sp_name),
                    formation_energy_ev=float(cast(Any, raw_e)),
                    metadata={"source": str(item.get("source", "ml_parameter_proposal"))},
                )
            )

    reaction_list: list[ReactionKinetics] = []
    raw_rxn = patch.get("reaction_kinetics", {})
    if isinstance(raw_rxn, Mapping):
        for rxn_name, item in raw_rxn.items():
            if not isinstance(item, Mapping):
                continue
            raw_ea = item.get("barrier_ev", item.get("activation_energy_ev_delta"))
            if raw_ea is None:
                continue
            raw_rev = item.get("reverse_barrier_ev")
            raw_pref = item.get("prefactor", 1.0e13)
            meta: dict[str, object] = {"source": str(item.get("source", "ml_parameter_proposal"))}
            if item.get("reorganization_energy_ev") is not None:
                meta["reorganization_energy_ev"] = float(
                    cast(Any, item["reorganization_energy_ev"])
                )
            reaction_list.append(
                ReactionKinetics(
                    reaction=str(rxn_name),
                    barrier_ev=float(cast(Any, raw_ea)),
                    reverse_barrier_ev=(None if raw_rev is None else float(cast(Any, raw_rev))),
                    prefactor=float(cast(Any, raw_pref)),
                    metadata=meta,
                )
            )

    hbond_list: list[HBondCorrection] = []
    raw_hb = patch.get("hbond_corrections", {})
    if isinstance(raw_hb, Mapping):
        for sp_name, item in raw_hb.items():
            if isinstance(item, Mapping) and item.get("correction_ev") is not None:
                hbond_list.append(
                    HBondCorrection(
                        species=str(item.get("species", sp_name)),
                        correction_ev=float(cast(Any, item["correction_ev"])),
                    )
                )

    dl_list: list[DoubleLayerCorrection] = []
    raw_dl = patch.get("double_layer", {})
    if isinstance(raw_dl, Mapping):
        for sp_name, item in raw_dl.items():
            if isinstance(item, Mapping):
                dl_list.append(
                    DoubleLayerCorrection(
                        species=str(item.get("species", sp_name)),
                        dipole_debye=float(cast(Any, item.get("dipole_debye", 0.0))),
                        polarizability_debye_per_v=float(
                            cast(Any, item.get("polarizability_debye_per_v", 0.0))
                        ),
                        pzc_v=float(cast(Any, item.get("pzc_v", 0.0))),
                        double_layer_thickness_angstrom=float(
                            cast(Any, item.get("double_layer_thickness_angstrom", 1.0))
                        ),
                    )
                )

    ec_list: list[ElectrochemAdjustment] = []
    raw_ec = patch.get("electrochem", {})
    if isinstance(raw_ec, Mapping):
        for rxn_name, item in raw_ec.items():
            if not isinstance(item, Mapping):
                continue
            ec_list.append(
                ElectrochemAdjustment(
                    reaction=str(item.get("reaction", rxn_name)),
                    electrons_transferred=int(cast(Any, item["electrons_transferred"])),
                    symmetry_factor=float(cast(Any, item.get("symmetry_factor", 0.5))),
                    kinetics_model=cast(Any, str(item.get("kinetics_model", "butler_volmer"))),
                    reorganization_energy_ev=(
                        None
                        if item.get("reorganization_energy_ev") is None
                        else float(cast(Any, item["reorganization_energy_ev"]))
                    ),
                    transition_state_dipole_debye=float(
                        cast(Any, item.get("transition_state_dipole_debye", 0.0))
                    ),
                    transition_state_polarizability_debye_per_v=float(
                        cast(Any, item.get("transition_state_polarizability_debye_per_v", 0.0))
                    ),
                    pzc_v=float(cast(Any, item.get("pzc_v", 0.0))),
                    double_layer_thickness_angstrom=float(
                        cast(Any, item.get("double_layer_thickness_angstrom", 1.0))
                    ),
                )
            )

    set_name = name or str(payload.get("proposal_id") or "ml_accepted_parameters")
    return ParameterSet(
        name=set_name,
        species_thermo=tuple(species_list),
        reaction_kinetics=tuple(reaction_list),
        electrochem=tuple(ec_list),
        double_layer=tuple(dl_list),
        hbond_corrections=tuple(hbond_list),
        provenance={
            "proposal_id": str(payload.get("proposal_id", "")),
            "model_id": str(payload.get("model_id", "")),
            "features_hash": str(payload.get("features_hash", "")),
        },
        metadata={
            "accepted_via": "--accept-validated-proposal",
            "source_kind": str(payload.get("source_kind", "")),
        },
    )


def inference_parameters_from_proposal(
    proposal_or_path: Mapping[str, object] | str | Path,
    *,
    accept_validated_proposal: bool = False,
    include_species: bool = False,
) -> dict[str, ParameterValue]:
    """Explicit opt-in converter from validated MLIP proposal priors to typed ParameterValues."""
    from hetkin.schema.parameters import parameter_value_from_mapping

    payload = _load_and_verify_proposal(
        proposal_or_path, accept_validated_proposal=accept_validated_proposal
    )
    priors = payload.get("inference_priors")
    if not isinstance(priors, Mapping):
        raise ValueError("proposal does not contain 'inference_priors'")
    raw_params = (
        priors.get("all_parameters") if include_species else priors.get("reaction_parameters")
    )
    if not isinstance(raw_params, Mapping):
        raise TypeError("proposal inference_priors parameters must be a mapping")
    out: dict[str, ParameterValue] = {}
    for param_name, spec in raw_params.items():
        if not isinstance(spec, Mapping):
            continue
        out[str(param_name)] = parameter_value_from_mapping(spec)
    return out


def write_parameter_proposal(
    features_path: str | Path,
    output_path: str | Path,
    *,
    proposal_id: str = "parameter_proposal_v1",
    model_id: str = "offline_structure_to_parameter_adapter",
    baseline_uncertainty: float = 0.05,
    max_uncertainty: float = 0.50,
    max_ood_score: float = 3.0,
) -> Path:
    """Write a parameter-proposal artifact (and optional MLIP inference priors) from JSON."""

    source_path = Path(features_path)
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{features_path} must contain a JSON object")
    if _is_mlip_payload(payload):
        eff_proposal_id = (
            "mlip_parameter_proposal_v1" if proposal_id == "parameter_proposal_v1" else proposal_id
        )
        eff_model_id = None if model_id == "offline_structure_to_parameter_adapter" else model_id
        proposal = build_mlip_parameter_proposal(
            payload,
            proposal_id=eff_proposal_id,
            model_id=eff_model_id,
            baseline_uncertainty=baseline_uncertainty,
            max_uncertainty=max_uncertainty,
            max_ood_score=max_ood_score,
            base_path=source_path.parent,
        )
    else:
        proposal = build_parameter_proposal(payload, proposal_id=proposal_id, model_id=model_id)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(proposal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    patch_path = output.with_name("parameter_set.patch.json")
    patch_path.write_text(
        json.dumps(proposal["parameter_set_patch"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if isinstance(proposal.get("inference_priors"), Mapping):
        priors_path = output.with_name("inference_priors.patch.json")
        priors_path.write_text(
            json.dumps(proposal["inference_priors"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return output


def build_mechanism_pruning_proposal(
    reactions: list[Mapping[str, object]],
    *,
    proposal_id: str = "mechanism_pruning_v1",
) -> dict[str, Any]:
    """Return advisory reaction-pruning proposals without editing mechanisms."""

    proposals: list[dict[str, object]] = []
    for index, reaction in enumerate(reactions):
        fallback_id = f"reaction_{index:04d}"
        reaction_id = str(reaction.get("reaction_id") or fallback_id)
        raw_support = reaction.get("support")
        if raw_support is None:
            raw_support = reaction.get("rate_support")
        support = coerce_finite_float(raw_support, default=0.0)
        uncertainty = coerce_finite_float(reaction.get("uncertainty"), default=1.0)
        risk = "high" if support <= 0.0 or uncertainty > 0.5 else "review"
        proposals.append(
            {
                "reaction_id": reaction_id,
                "score": max(0.0, 1.0 - support),
                "uncertainty": uncertainty,
                "risk_label": risk,
                "required_action": "physical_rerun_before_pruning",
            }
        )
    return {
        "kind": "hetkin_ml_mechanism_pruning_proposal",
        "proposal_id": proposal_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "proposal_status": "review-required",
        "validation_status": "provisional",
        "proposals": proposals,
        "boundary": (
            "Advisory mechanism review only; it never deletes reactions or changes "
            "canonical mechanisms automatically."
        ),
    }


def validate_parameter_proposal(
    payload_or_path: Mapping[str, object] | str | Path,
) -> dict[str, Any]:
    """Validate the safety contract for one parameter proposal."""

    payload = (
        json.loads(Path(payload_or_path).read_text(encoding="utf-8"))
        if isinstance(payload_or_path, (str, Path))
        else dict(payload_or_path)
    )
    runtime_integration = payload.get("runtime_integration")
    checks = {
        "kind": payload.get("kind") == "hetkin_ml_parameter_proposal",
        "schema_version": payload.get("schema_version") == ML_PARAMETER_PROPOSAL_SCHEMA_VERSION,
        "proposal_status": payload.get("proposal_status") == "review-required",
        "patch_mapping": isinstance(payload.get("parameter_set_patch"), Mapping),
        "uncertainty": bool(payload.get("uncertainty")),
        "runtime_default_denied": (
            isinstance(runtime_integration, Mapping)
            and runtime_integration.get("allowed_by_default") is False
        ),
        "boundary": "does not replace hetkin run" in str(payload.get("boundary", "")),
    }
    return {
        "kind": "hetkin_ml_parameter_proposal_validation_report",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
    }


def _numeric_mapping(value: object) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): float(item)
        for key, item in value.items()
        if isinstance(item, (int, float)) and not isinstance(item, bool)
    }


def _hash_payload(payload: Mapping[str, object]) -> str:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


__all__ = [
    "build_mechanism_pruning_proposal",
    "build_mlip_parameter_proposal",
    "build_parameter_proposal",
    "inference_parameters_from_proposal",
    "parameter_set_from_proposal",
    "validate_parameter_proposal",
    "write_parameter_proposal",
]
