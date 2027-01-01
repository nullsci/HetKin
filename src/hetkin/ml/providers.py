#!/usr/bin/env python3
"""Provider interfaces and guarded implementations for HetKin ML extensions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Protocol

from hetkin.core.units import K_B_EV

from .constraints import (
    GuardedFallback,
    enforce_detailed_balance,
    guarded_scalar_correction,
    positive_rate,
)
from .corrections import BarrierDeltaNet, ElectrochemResidualNet, ThermoDeltaNet
from .schema import (
    MLIPBundle,
    MLIPReactionEntry,
    MLIPSpeciesEntry,
    PredictionWithUncertainty,
)


class RateProvider(Protocol):
    """Rate provider contract for physics-constrained ML augmentation."""

    def forward_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return positive forward rates for legal states."""

    def reverse_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return positive reverse rates for legal states."""


class ThermoProvider(Protocol):
    """Thermodynamic provider contract for ML-corrected free energies."""

    def species_free_energy(self, species: str, conditions: object, features: object) -> float:
        """Return one species free energy in eV."""

    def reaction_delta_g(self, reaction: str, conditions: object, features: object) -> float:
        """Return one reaction free-energy change in eV."""


class SurrogatePredictor(Protocol):
    """ML predictor that never replaces ``hetkin run`` canonical outputs."""

    def predict(
        self,
        problem: object,
        conditions: object | None = None,
        *,
        return_uncertainty: bool = True,
    ) -> PredictionWithUncertainty:
        """Return ML-only prediction payload with uncertainty diagnostics."""


@dataclass(frozen=True, slots=True)
class ArrheniusRateProvider:
    """Small Arrhenius rate provider for corrected-rate tests and adapters."""

    pre_exponential: Mapping[str, float]
    activation_energy_ev: Mapping[str, float]
    reverse_pre_exponential: Mapping[str, float] | None = None
    reverse_activation_energy_ev: Mapping[str, float] | None = None
    temperature_key: str = "temperature_k"

    def forward_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return Arrhenius forward rates."""

        return self._rates(self.pre_exponential, self.activation_energy_ev, conditions)

    def reverse_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return Arrhenius reverse rates when reverse parameters are available."""

        if self.reverse_pre_exponential is None or self.reverse_activation_energy_ev is None:
            return {reaction: 0.0 for reaction in self.pre_exponential}
        return self._rates(
            self.reverse_pre_exponential,
            self.reverse_activation_energy_ev,
            conditions,
        )

    def _rates(
        self,
        pre_exponential: Mapping[str, float],
        activation_energy_ev: Mapping[str, float],
        conditions: object,
    ) -> dict[str, float]:
        temperature = _mapping_or_attr(conditions, self.temperature_key, 298.15)
        kbt = K_B_EV * float(temperature)
        if kbt <= 0.0:
            raise ValueError("temperature_k must be positive")
        rates: dict[str, float] = {}
        for reaction, prefactor in pre_exponential.items():
            barrier = float(activation_energy_ev.get(reaction, 0.0))
            exponent = min(700.0, max(-700.0, -barrier / kbt))
            rates[str(reaction)] = positive_rate(float(prefactor) * math.exp(exponent))
        return rates


@dataclass(frozen=True, slots=True)
class NeuralBarrierCorrectionProvider:
    """Rate provider that applies barrier deltas to a base provider."""

    base_provider: RateProvider
    correction_model: BarrierDeltaNet
    reaction_features: Mapping[str, Mapping[str, float]]
    reaction_delta_g_ev: Mapping[str, float] | None = None
    event_legality: Mapping[str, bool] | None = None
    temperature_key: str = "temperature_k"
    max_uncertainty: float | None = None
    uncertainty_by_reaction: Mapping[str, float] | None = None
    max_ood_score: float | None = None
    ood_score_by_reaction: Mapping[str, float] | None = None

    def forward_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return corrected forward rates for legal reactions/events."""

        base_rates = self.base_provider.forward_rates(state, conditions, params, model_state)
        temperature = float(_mapping_or_attr(conditions, self.temperature_key, 298.15))
        legality = {str(key): bool(value) for key, value in (self.event_legality or {}).items()}
        corrected: dict[str, float] = {}
        for reaction, rate in base_rates.items():
            reaction_id = str(reaction)
            if not legality.get(reaction_id, True):
                corrected[reaction_id] = 0.0
                continue
            ml_rate = self.correction_model.corrected_rate(
                reaction_id,
                rate,
                self.reaction_features.get(reaction_id, {}),
                temperature_k=temperature,
                event_is_legal=True,
            )
            decision = self.guarded_rate_decision(reaction_id, float(rate), ml_rate)
            corrected[reaction_id] = decision.value
        return corrected

    def reverse_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return detailed-balance reverse rates when thermo data are supplied."""

        if self.reaction_delta_g_ev is None:
            return self.base_provider.reverse_rates(state, conditions, params, model_state)
        temperature = float(_mapping_or_attr(conditions, self.temperature_key, 298.15))
        return enforce_detailed_balance(
            self.forward_rates(state, conditions, params, model_state),
            self.reaction_delta_g_ev,
            temperature,
        )

    def guarded_rate_decision(
        self,
        reaction: str,
        base_rate: float,
        ml_rate: float,
    ) -> GuardedFallback:
        """Return guarded fallback metadata for one corrected rate."""

        uncertainty = (
            None
            if self.uncertainty_by_reaction is None
            else self.uncertainty_by_reaction.get(reaction)
        )
        ood_score = (
            None if self.ood_score_by_reaction is None else self.ood_score_by_reaction.get(reaction)
        )
        return guarded_scalar_correction(
            ml_value=positive_rate(ml_rate),
            fallback_value=positive_rate(base_rate),
            guard_report=self.correction_model.validate(),
            uncertainty=uncertainty,
            max_uncertainty=self.max_uncertainty,
            ood_score=ood_score,
            max_ood_score=self.max_ood_score,
        )


@dataclass(frozen=True, slots=True)
class DictThermoProvider:
    """Mapping-backed thermo provider for tests and serialized correction artifacts."""

    species_free_energies_ev: Mapping[str, float]
    reaction_delta_g_ev: Mapping[str, float]

    def species_free_energy(self, species: str, conditions: object, features: object) -> float:
        """Return one mapping-backed species free energy."""

        return float(self.species_free_energies_ev.get(species, 0.0))

    def reaction_delta_g(self, reaction: str, conditions: object, features: object) -> float:
        """Return one mapping-backed reaction delta-G."""

        return float(self.reaction_delta_g_ev.get(reaction, 0.0))


@dataclass(frozen=True, slots=True)
class CorrectedThermoProvider:
    """Thermo provider that adds transparent ML delta corrections."""

    base_provider: ThermoProvider
    correction_model: ThermoDeltaNet
    max_uncertainty: float | None = None
    uncertainty_by_species: Mapping[str, float] | None = None
    max_ood_score: float | None = None
    ood_score_by_species: Mapping[str, float] | None = None

    def species_free_energy(self, species: str, conditions: object, features: object) -> float:
        """Return corrected species free energy."""

        feature_mapping = _as_mapping(features)
        base_value = self.base_provider.species_free_energy(species, conditions, features)
        corrected = self.correction_model.corrected_species_free_energy(
            species,
            base_value,
            feature_mapping,
        )
        return self.guarded_species_decision(species, base_value, corrected).value

    def reaction_delta_g(self, reaction: str, conditions: object, features: object) -> float:
        """Return base reaction delta-G plus any reaction-keyed delta fallback."""

        feature_mapping = _as_mapping(features)
        base_value = self.base_provider.reaction_delta_g(reaction, conditions, features)
        corrected = base_value + self.correction_model.predict_delta_g(reaction, feature_mapping)
        return self.guarded_species_decision(reaction, base_value, corrected).value

    def guarded_species_decision(
        self,
        species: str,
        base_value: float,
        corrected_value: float,
    ) -> GuardedFallback:
        """Return guarded fallback metadata for one thermo correction."""

        uncertainty = (
            None
            if self.uncertainty_by_species is None
            else self.uncertainty_by_species.get(species)
        )
        ood_score = (
            None if self.ood_score_by_species is None else self.ood_score_by_species.get(species)
        )
        return guarded_scalar_correction(
            ml_value=corrected_value,
            fallback_value=base_value,
            guard_report=self.correction_model.validate(),
            uncertainty=uncertainty,
            max_uncertainty=self.max_uncertainty,
            ood_score=ood_score,
            max_ood_score=self.max_ood_score,
        )


@dataclass(frozen=True, slots=True)
class ElectrochemResidualProvider:
    """Provider-style wrapper for bounded electrochemical residual corrections."""

    correction_model: ElectrochemResidualNet
    max_uncertainty: float | None = None
    uncertainty: float | None = None
    max_ood_score: float | None = None
    ood_score: float | None = None

    def current_density(
        self,
        base_current_density: float,
        features: Mapping[str, float],
        *,
        potential_v: float | None = None,
        ph: float | None = None,
    ) -> float:
        """Return base current density plus bounded residual."""

        corrected = self.correction_model.corrected_current_density(
            base_current_density,
            features,
            potential_v=potential_v,
            ph=ph,
        )
        return self.guarded_current_decision(base_current_density, corrected).value

    def guarded_current_decision(
        self,
        base_current_density: float,
        corrected_current_density: float,
    ) -> GuardedFallback:
        """Return guarded fallback metadata for one electrochemical residual."""

        return guarded_scalar_correction(
            ml_value=corrected_current_density,
            fallback_value=base_current_density,
            guard_report=self.correction_model.validate(),
            uncertainty=self.uncertainty,
            max_uncertainty=self.max_uncertainty,
            ood_score=self.ood_score,
            max_ood_score=self.max_ood_score,
        )


@dataclass(frozen=True, slots=True)
class PhysicsGuardedSurrogatePredictor:
    """Decorator that marks predictions as ML-only and appends guard warnings."""

    predictor: SurrogatePredictor
    min_domain_score: float = 0.5
    max_uncertainty: float | None = None

    def predict(
        self,
        problem: object,
        conditions: object | None = None,
        *,
        return_uncertainty: bool = True,
    ) -> PredictionWithUncertainty:
        """Return guarded prediction without invoking or replacing physical runs."""

        payload = self.predictor.predict(
            problem,
            conditions,
            return_uncertainty=return_uncertainty,
        )
        warnings = list(payload.warnings)
        if payload.domain_score < self.min_domain_score:
            warnings.append(
                "domain score below guarded surrogate threshold; run HetKin physics solver"
            )
        if self.max_uncertainty is not None and payload.uncertainty:
            largest_uncertainty = max(float(value) for value in payload.uncertainty.values())
            if largest_uncertainty > self.max_uncertainty:
                warnings.append(
                    "uncertainty exceeds guarded surrogate limit; run HetKin physics solver"
                )
        return replace(
            payload,
            warnings=tuple(warnings),
            source="ml_prediction_physics_guarded_not_hetkin_run",
        )


def latent_ood_score(
    embedding: Sequence[float],
    *,
    reference_mean: Sequence[float] | None = None,
    reference_std: Sequence[float] | None = None,
    cov_inv: Sequence[Sequence[float]] | None = None,
) -> tuple[float, float]:
    """Compute standardized RMS latent-space OOD score and normalized domain score in ``(0, 1]``."""

    vec = [float(val) for val in embedding]
    dim = len(vec)
    if dim == 0:
        return 0.0, 1.0
    if reference_mean is None:
        return 0.0, 1.0
    mean_vec = [float(val) for val in reference_mean]
    if len(mean_vec) != dim:
        raise ValueError(
            f"latent embedding length {dim} does not match reference mean length {len(mean_vec)}"
        )
    diff = [v - m for v, m in zip(vec, mean_vec, strict=True)]
    if cov_inv is not None:
        import numpy as np

        diff_arr = np.asarray(diff, dtype=float)
        prec = np.asarray(cov_inv, dtype=float)
        if prec.shape != (dim, dim):
            raise ValueError(f"cov_inv shape {prec.shape} does not match embedding dim {dim}")
        dist_sq = max(0.0, float(diff_arr @ prec @ diff_arr))
        ood = math.sqrt(dist_sq / dim)
    else:
        if reference_std is not None:
            std_vec = [max(float(s), 1.0e-8) for s in reference_std]
            if len(std_vec) != dim:
                raise ValueError(
                    f"reference_std length {len(std_vec)} does not match embedding dim {dim}"
                )
        else:
            std_vec = [1.0] * dim
        sq_sum = sum((d / s) ** 2 for d, s in zip(diff, std_vec, strict=True))
        ood = math.sqrt(sq_sum / dim)
    return float(ood), float(1.0 / (1.0 + ood))


def _resolve_entry_ood_score(
    explicit_ood: float | None,
    embedding: tuple[float, ...],
    reference_stats: Mapping[str, object],
) -> float | None:
    if explicit_ood is not None:
        return float(explicit_ood)
    if not embedding or not reference_stats:
        return None
    raw_mean = reference_stats.get("mean")
    if not isinstance(raw_mean, Sequence) or isinstance(raw_mean, (str, bytes)):
        return None
    raw_std = reference_stats.get("std")
    std_seq = (
        raw_std if isinstance(raw_std, Sequence) and not isinstance(raw_std, (str, bytes)) else None
    )
    raw_cov_inv = reference_stats.get("cov_inv")
    cov_inv_seq = (
        raw_cov_inv
        if isinstance(raw_cov_inv, Sequence) and not isinstance(raw_cov_inv, (str, bytes))
        else None
    )
    ood, _ = latent_ood_score(
        embedding,
        reference_mean=raw_mean,
        reference_std=std_seq,
        cov_inv=cov_inv_seq,
    )
    return ood


def _species_free_energy_ev(entry: MLIPSpeciesEntry) -> float:
    return float(
        entry.adsorption_energy_ev + entry.zpe_ts_correction_ev + entry.hbond_correction_ev
    )


@dataclass(frozen=True, slots=True)
class MLIPThermoProvider:
    """Guarded offline-MLIP thermodynamic provider consuming :class:`MLIPBundle` artifacts.

    Never executes PyTorch at runtime: operates strictly on exported adsorption
    energies, ZPE/solvation shifts, committee standard deviations, and latent
    OOD diagnostics, falling back to ``base_provider`` on guard failures.
    """

    bundle: MLIPBundle
    base_provider: ThermoProvider | None = None
    baseline_uncertainty_ev: float = 0.10
    max_uncertainty_ev: float | None = 0.25
    max_ood_score: float | None = 3.0
    reaction_equations: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]] = field(
        default_factory=dict
    )

    def _entries_for_species(self, species: str) -> tuple[MLIPSpeciesEntry, ...]:
        return tuple(item for item in self.bundle.species if item.species == species)

    def species_entry_summary(self, species: str) -> tuple[float, float, float | None]:
        """Return weighted ``(free_energy_ev, ensemble_std_ev, max_ood_score)`` across sites."""
        entries = self._entries_for_species(species)
        if not entries:
            raise KeyError(
                f"MLIPBundle {self.bundle.bundle_id!r} contains no entry for {species!r}"
            )
        weights = [max(0.0, float(item.site_weight)) for item in entries]
        total_w = sum(weights)
        if total_w <= 0.0:
            weights = [1.0] * len(entries)
            total_w = float(len(entries))
        energies = [_species_free_energy_ev(item) for item in entries]
        mean_e = sum(w * e for w, e in zip(weights, energies, strict=True)) / total_w
        mean_var_ens = (
            sum(
                w * (float(item.ensemble_std_ev) ** 2)
                for w, item in zip(weights, entries, strict=True)
            )
            / total_w
        )
        site_spread_var = (
            sum(w * ((e - mean_e) ** 2) for w, e in zip(weights, energies, strict=True)) / total_w
            if len(entries) > 1
            else 0.0
        )
        ens_std = math.sqrt(max(0.0, mean_var_ens + site_spread_var))
        oods = [
            _resolve_entry_ood_score(
                item.ood_score, item.latent_embedding, self.bundle.latent_reference_stats
            )
            for item in entries
        ]
        finite_oods = [val for val in oods if val is not None]
        max_ood = max(finite_oods) if finite_oods else None
        return float(mean_e), float(ens_std), max_ood

    def combined_uncertainty_ev(self, species: str) -> float:
        """Total prior standard deviation combining committee variance and DFT baseline error."""
        _, ens_std, _ = self.species_entry_summary(species)
        return math.sqrt(ens_std * ens_std + float(self.baseline_uncertainty_ev) ** 2)

    def guarded_species_decision(self, species: str) -> GuardedFallback:
        """Evaluate uncertainty & OOD gates for one species against ``base_provider``."""
        entries = self._entries_for_species(species)
        fallback = (
            self.base_provider.species_free_energy(species, {}, {})
            if self.base_provider is not None
            else 0.0
        )
        if not entries:
            return GuardedFallback(
                use_ml=False,
                value=float(fallback),
                fallback_value=float(fallback),
                reason="missing_mlip_species",
                warnings=(f"warning:missing_species:{species!r}:using fallback value",),
            )
        mean_e, ens_std, ood = self.species_entry_summary(species)
        return guarded_scalar_correction(
            ml_value=mean_e,
            fallback_value=fallback,
            uncertainty=ens_std,
            max_uncertainty=self.max_uncertainty_ev,
            ood_score=ood,
            max_ood_score=self.max_ood_score,
        )

    def effective_species_free_energies(self) -> dict[str, float]:
        """Return guarded effective formation energies (eV) keyed by species name."""
        names = tuple(dict.fromkeys(item.species for item in self.bundle.species))
        return {name: self.guarded_species_decision(name).value for name in names}

    def species_free_energy(self, species: str, conditions: object, features: object) -> float:
        """Return guarded free energy in eV for ``species``."""
        del conditions, features
        return self.guarded_species_decision(species).value

    def reaction_delta_g(self, reaction: str, conditions: object, features: object) -> float:
        """Compute reaction free-energy change in eV from ``reaction_equations`` or fallback."""
        stoich = self.reaction_equations.get(reaction)
        if stoich is None:
            if self.base_provider is not None:
                return self.base_provider.reaction_delta_g(reaction, conditions, features)
            return 0.0
        reactants, products = stoich
        g_map = self.effective_species_free_energies()
        g_map.update(self.bundle.gas_references_ev)
        delta_g = 0.0
        for sp, coeff in products.items():
            delta_g += float(coeff) * float(g_map.get(sp, 0.0))
        for sp, coeff in reactants.items():
            delta_g -= float(coeff) * float(g_map.get(sp, 0.0))
        return float(delta_g)

    def site_resolved_free_energies(
        self,
    ) -> dict[str, dict[str, tuple[float, float, float | None]]]:
        """Return ``{site_id: {species: (free_energy_ev, ensemble_std_ev, ood_score)}}``."""
        grouped: dict[str, dict[str, tuple[float, float, float | None]]] = {}
        for item in self.bundle.species:
            ood = _resolve_entry_ood_score(
                item.ood_score, item.latent_embedding, self.bundle.latent_reference_stats
            )
            grouped.setdefault(item.site_id, {})[item.species] = (
                _species_free_energy_ev(item),
                float(item.ensemble_std_ev),
                ood,
            )
        return grouped


@dataclass(frozen=True, slots=True)
class MLIPRateProvider:
    """Guarded offline-MLIP rate provider enforcing positivity and detailed balance."""

    bundle: MLIPBundle
    thermo_provider: MLIPThermoProvider | None = None
    base_provider: RateProvider | None = None
    default_prefactor: float = 1.0e13
    baseline_uncertainty_ev: float = 0.10
    max_uncertainty_ev: float | None = 0.25
    max_ood_score: float | None = 3.0
    temperature_key: str = "temperature_k"

    def _entry_by_reaction(self) -> dict[str, MLIPReactionEntry]:
        return {item.reaction: item for item in self.bundle.reactions}

    def combined_uncertainty_ev(self, reaction: str) -> float:
        """Total prior standard deviation combining MLIP NEB committee std and DFT error."""
        entry = self._entry_by_reaction()[reaction]
        return math.sqrt(
            float(entry.ensemble_std_ev) ** 2 + float(self.baseline_uncertainty_ev) ** 2
        )

    def guarded_barrier_decision(
        self, reaction: str, *, fallback_barrier_ev: float = 0.0
    ) -> GuardedFallback:
        """Validate barrier committee variance & TS latent OOD distance."""
        entry = self._entry_by_reaction().get(reaction)
        if entry is None:
            return GuardedFallback(
                use_ml=False,
                value=float(fallback_barrier_ev),
                fallback_value=float(fallback_barrier_ev),
                reason="missing_mlip_reaction",
                warnings=(f"warning:missing_reaction:{reaction!r}:using fallback value",),
            )
        ood = _resolve_entry_ood_score(
            entry.ood_score, entry.ts_latent_embedding, self.bundle.latent_reference_stats
        )
        return guarded_scalar_correction(
            ml_value=float(entry.barrier_ev),
            fallback_value=float(fallback_barrier_ev),
            uncertainty=float(entry.ensemble_std_ev),
            max_uncertainty=self.max_uncertainty_ev,
            ood_score=ood,
            max_ood_score=self.max_ood_score,
        )

    def forward_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Compute Arrhenius forward rates for MLIP reactions with guardrails."""
        base_rates = (
            dict(self.base_provider.forward_rates(state, conditions, params, model_state))
            if self.base_provider is not None
            else {}
        )
        temperature = float(_mapping_or_attr(conditions, self.temperature_key, 298.15))
        kbt = K_B_EV * temperature
        if kbt <= 0.0:
            raise ValueError("temperature_k must be positive")
        rates: dict[str, float] = {}
        for item in self.bundle.reactions:
            prefactor = (
                float(item.prefactor)
                if item.prefactor is not None
                else float(self.default_prefactor)
            )
            ml_rate = positive_rate(
                prefactor * math.exp(min(700.0, max(-700.0, -float(item.barrier_ev) / kbt)))
            )
            fallback_rate = float(base_rates.get(item.reaction, ml_rate))
            ood = _resolve_entry_ood_score(
                item.ood_score, item.ts_latent_embedding, self.bundle.latent_reference_stats
            )
            decision = guarded_scalar_correction(
                ml_value=ml_rate,
                fallback_value=positive_rate(fallback_rate),
                uncertainty=float(item.ensemble_std_ev),
                max_uncertainty=self.max_uncertainty_ev,
                ood_score=ood,
                max_ood_score=self.max_ood_score,
            )
            rates[item.reaction] = positive_rate(decision.value)
        return rates

    def reverse_rates(
        self,
        state: object,
        conditions: object,
        params: object,
        model_state: object | None = None,
    ) -> Mapping[str, float]:
        """Return reverse rates satisfying thermodynamic detailed balance."""
        fwd = self.forward_rates(state, conditions, params, model_state)
        temperature = float(_mapping_or_attr(conditions, self.temperature_key, 298.15))
        kbt = K_B_EV * temperature
        if self.thermo_provider is not None and self.thermo_provider.reaction_equations:
            delta_g = {
                item.reaction: self.thermo_provider.reaction_delta_g(item.reaction, conditions, {})
                for item in self.bundle.reactions
            }
            return enforce_detailed_balance(fwd, delta_g, temperature)
        rates: dict[str, float] = {}
        for item in self.bundle.reactions:
            if item.reverse_barrier_ev is not None:
                prefactor = (
                    float(item.prefactor)
                    if item.prefactor is not None
                    else float(self.default_prefactor)
                )
                rates[item.reaction] = positive_rate(
                    prefactor
                    * math.exp(min(700.0, max(-700.0, -float(item.reverse_barrier_ev) / kbt)))
                )
            elif self.base_provider is not None:
                base_rev = self.base_provider.reverse_rates(state, conditions, params, model_state)
                rates[item.reaction] = positive_rate(float(base_rev.get(item.reaction, 0.0)))
            else:
                rates[item.reaction] = 0.0
        return rates


def _mapping_or_attr(source: object, key: str, default: float) -> float:
    if isinstance(source, Mapping):
        return float(source.get(key, default))
    return float(getattr(source, key, default))


def _as_mapping(value: object) -> Mapping[str, float]:
    if isinstance(value, Mapping):
        return {str(key): float(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        payload = value.__dict__
        if isinstance(payload, Mapping):
            return {
                str(key): float(item)
                for key, item in payload.items()
                if isinstance(item, int | float)
            }
    return {}


__all__ = [
    "ArrheniusRateProvider",
    "CorrectedThermoProvider",
    "DictThermoProvider",
    "ElectrochemResidualProvider",
    "MLIPRateProvider",
    "MLIPThermoProvider",
    "NeuralBarrierCorrectionProvider",
    "PhysicsGuardedSurrogatePredictor",
    "RateProvider",
    "SurrogatePredictor",
    "ThermoProvider",
    "latent_ood_score",
]
