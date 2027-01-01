#!/usr/bin/env python3
"""Physics guardrails for optional HetKin ML helpers.

The helpers in this module validate or project ML-side quantities before they
are handed to physics code.  They intentionally do not execute HetKin runs or
replace canonical solver outputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from hetkin.core.units import K_B_EV

BOLTZMANN_EV_PER_K = K_B_EV


@dataclass(frozen=True, slots=True)
class ConstraintViolation:
    """One machine-readable physics-constraint violation."""

    code: str
    message: str
    severity: str = "error"


@dataclass(frozen=True, slots=True)
class PhysicsConstraintReport:
    """Validation report for ML-side physical constraints."""

    ok: bool
    violations: tuple[ConstraintViolation, ...] = ()

    @property
    def warnings(self) -> tuple[str, ...]:
        """Return warning/error messages as compact strings."""

        return tuple(
            f"{violation.severity}:{violation.code}:{violation.message}"
            for violation in self.violations
        )


@dataclass(frozen=True, slots=True)
class GuardedFallback:
    """Machine-readable fallback decision for guarded ML corrections."""

    use_ml: bool
    value: float
    fallback_value: float
    reason: str
    warnings: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, object]:
        """Return a deterministic JSON-ready fallback payload."""

        return {
            "use_ml": self.use_ml,
            "value": self.value,
            "fallback_value": self.fallback_value,
            "reason": self.reason,
            "warnings": list(self.warnings),
            "source": "physics_guarded_fallback",
        }


def guarded_scalar_correction(
    *,
    ml_value: float,
    fallback_value: float,
    guard_report: PhysicsConstraintReport | None = None,
    uncertainty: float | None = None,
    max_uncertainty: float | None = None,
    ood_score: float | None = None,
    max_ood_score: float | None = None,
) -> GuardedFallback:
    """Choose an ML scalar only when guard checks pass."""

    warnings: list[str] = []
    if guard_report is not None and not guard_report.ok:
        warnings.extend(guard_report.warnings)
    if (
        uncertainty is not None
        and max_uncertainty is not None
        and float(uncertainty) > float(max_uncertainty)
    ):
        warnings.append("warning:uncertainty_exceeds_guard:using fallback value")
    if (
        ood_score is not None
        and max_ood_score is not None
        and float(ood_score) > float(max_ood_score)
    ):
        warnings.append("warning:ood_score_exceeds_guard:using fallback value")
    numeric_ml = float(ml_value)
    if not math.isfinite(numeric_ml):
        warnings.append("error:ml_value_nonfinite:using fallback value")
    if warnings:
        return GuardedFallback(
            use_ml=False,
            value=float(fallback_value),
            fallback_value=float(fallback_value),
            reason="guard_failed",
            warnings=tuple(warnings),
        )
    return GuardedFallback(
        use_ml=True,
        value=numeric_ml,
        fallback_value=float(fallback_value),
        reason="guard_passed",
        warnings=(),
    )


def positive_rate(value: float, *, floor: float = 0.0) -> float:
    """Project one scalar rate to a finite non-negative value."""

    rate = float(value)
    if not math.isfinite(rate):
        return float(floor)
    return max(float(floor), rate)


def log_rate_transform(rate: float, *, eps: float = 1.0e-300) -> tuple[float, float]:
    """Represent a signed rate as ``(sign, log10(abs(rate) + eps))``."""

    numeric_rate = float(rate)
    if numeric_rate > 0.0:
        sign = 1.0
    elif numeric_rate < 0.0:
        sign = -1.0
    else:
        sign = 0.0
    return sign, math.log10(abs(numeric_rate) + float(eps))


def inverse_log_rate_transform(sign: float, log_abs_rate: float, *, eps: float = 1.0e-300) -> float:
    """Invert :func:`log_rate_transform` while keeping zero signs exact."""

    numeric_sign = float(sign)
    if numeric_sign == 0.0:
        return 0.0
    magnitude = max(0.0, (10.0 ** float(log_abs_rate)) - float(eps))
    return math.copysign(magnitude, numeric_sign)


def softmax_by_site_group(
    logits: Mapping[str, float],
    site_groups: Mapping[str, str],
    *,
    site_inventories: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Project raw coverage logits to non-negative site-normalized coverages."""

    grouped_species: dict[str, list[str]] = {}
    for species, site_group in site_groups.items():
        grouped_species.setdefault(str(site_group), []).append(str(species))
    inventories = {str(key): float(value) for key, value in (site_inventories or {}).items()}
    projected: dict[str, float] = {}
    for site_group, species_names in grouped_species.items():
        inventory = inventories.get(site_group, 1.0)
        raw_values = [float(logits.get(species, 0.0)) for species in species_names]
        finite_values = [value if math.isfinite(value) else 0.0 for value in raw_values]
        offset = max(finite_values) if finite_values else 0.0
        exp_values = [math.exp(value - offset) for value in finite_values]
        denominator = sum(exp_values)
        if denominator <= 0.0 or not math.isfinite(denominator):
            share = inventory / max(1, len(species_names))
            for species in species_names:
                projected[species] = share
            continue
        for species, exp_value in zip(species_names, exp_values, strict=True):
            projected[species] = inventory * exp_value / denominator
    return projected


def normalize_site_coverages(
    coverages: Mapping[str, float],
    site_groups: Mapping[str, str],
    *,
    site_inventories: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Clip negative coverages to zero and normalize within each site group."""

    grouped_species: dict[str, list[str]] = {}
    for species, site_group in site_groups.items():
        grouped_species.setdefault(str(site_group), []).append(str(species))
    inventories = {str(key): float(value) for key, value in (site_inventories or {}).items()}
    normalized: dict[str, float] = {}
    for site_group, species_names in grouped_species.items():
        inventory = inventories.get(site_group, 1.0)
        clipped_values = [
            (
                max(0.0, float(coverages.get(species, 0.0)))
                if math.isfinite(float(coverages.get(species, 0.0)))
                else 0.0
            )
            for species in species_names
        ]
        total = sum(clipped_values)
        if total <= 0.0:
            share = inventory / max(1, len(species_names))
            for species in species_names:
                normalized[species] = share
            continue
        for species, value in zip(species_names, clipped_values, strict=True):
            normalized[species] = inventory * value / total
    return normalized


def validate_coverage_constraints(
    coverages: Mapping[str, float],
    site_groups: Mapping[str, str],
    *,
    site_inventories: Mapping[str, float] | None = None,
    tolerance: float = 1.0e-8,
) -> PhysicsConstraintReport:
    """Validate non-negative coverages and per-site inventory sums."""

    violations: list[ConstraintViolation] = []
    inventories = {str(key): float(value) for key, value in (site_inventories or {}).items()}
    grouped_species: dict[str, list[str]] = {}
    for species, site_group in site_groups.items():
        grouped_species.setdefault(str(site_group), []).append(str(species))
    for species in site_groups:
        value = float(coverages.get(species, 0.0))
        if not math.isfinite(value):
            violations.append(
                ConstraintViolation(
                    "coverage_nonfinite",
                    f"coverage for {species} is not finite",
                )
            )
        elif value < -float(tolerance):
            violations.append(
                ConstraintViolation(
                    "coverage_negative",
                    f"coverage for {species} is below zero: {value}",
                )
            )
    for site_group, species_names in grouped_species.items():
        inventory = inventories.get(site_group, 1.0)
        total = sum(float(coverages.get(species, 0.0)) for species in species_names)
        if abs(total - inventory) > float(tolerance):
            violations.append(
                ConstraintViolation(
                    "coverage_site_sum",
                    f"site group {site_group} sums to {total}, expected {inventory}",
                )
            )
    return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))


def detailed_balance_reverse_rate(
    forward_rate: float,
    reaction_delta_g_ev: float,
    temperature_k: float,
    *,
    floor: float = 0.0,
) -> float:
    """Compute reverse rate from ``kf / kr = exp(-delta_g / kBT)``."""

    kbt = _thermal_energy_ev(temperature_k)
    exponent = _bounded_exponent(float(reaction_delta_g_ev) / kbt)
    return positive_rate(forward_rate, floor=floor) * math.exp(exponent)


def enforce_detailed_balance(
    forward_rates: Mapping[str, float],
    reaction_delta_g_ev: Mapping[str, float],
    temperature_k: float,
    *,
    floor: float = 0.0,
) -> dict[str, float]:
    """Derive reverse rates from forward rates and thermodynamic delta-G."""

    return {
        str(reaction): detailed_balance_reverse_rate(
            rate,
            reaction_delta_g_ev.get(reaction, 0.0),
            temperature_k,
            floor=floor,
        )
        for reaction, rate in forward_rates.items()
    }


def validate_detailed_balance(
    forward_rates: Mapping[str, float],
    reverse_rates: Mapping[str, float],
    reaction_delta_g_ev: Mapping[str, float],
    temperature_k: float,
    *,
    relative_tolerance: float = 1.0e-6,
) -> PhysicsConstraintReport:
    """Validate reversible rates against ``kf / kr = exp(-delta_g / kBT)``."""

    violations: list[ConstraintViolation] = []
    kbt = _thermal_energy_ev(temperature_k)
    for reaction, forward_rate in forward_rates.items():
        if reaction not in reverse_rates:
            violations.append(
                ConstraintViolation("detailed_balance_missing_reverse", f"{reaction} has no kr")
            )
            continue
        kf = positive_rate(forward_rate)
        kr = positive_rate(reverse_rates[reaction])
        if kf <= 0.0 or kr <= 0.0:
            violations.append(
                ConstraintViolation("detailed_balance_nonpositive", f"{reaction} has kf/kr <= 0")
            )
            continue
        expected_log_ratio = -float(reaction_delta_g_ev.get(reaction, 0.0)) / kbt
        actual_log_ratio = math.log(kf / kr)
        scale = max(1.0, abs(expected_log_ratio))
        if abs(actual_log_ratio - expected_log_ratio) > float(relative_tolerance) * scale:
            violations.append(
                ConstraintViolation(
                    "detailed_balance_mismatch",
                    f"{reaction} log(kf/kr)={actual_log_ratio} expected {expected_log_ratio}",
                )
            )
    return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))


def validate_electrochem_bounds(
    *,
    symmetry_factor: float | None = None,
    electrons_transferred: int | float | None = None,
    potential_v: float | None = None,
    ph: float | None = None,
) -> PhysicsConstraintReport:
    """Validate bounded electrochemical ML inputs or residual parameters."""

    violations: list[ConstraintViolation] = []
    if symmetry_factor is not None:
        alpha = float(symmetry_factor)
        if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
            violations.append(
                ConstraintViolation(
                    "electrochem_symmetry_factor_bounds",
                    f"symmetry_factor must be within [0, 1], got {alpha}",
                )
            )
    if electrons_transferred is not None:
        electrons = float(electrons_transferred)
        if (
            not math.isfinite(electrons)
            or electrons < 0.0
            or abs(electrons - round(electrons)) > 1.0e-12
        ):
            violations.append(
                ConstraintViolation(
                    "electrochem_electron_stoichiometry",
                    f"electrons_transferred must be a non-negative integer, got {electrons}",
                )
            )
    if potential_v is not None and not math.isfinite(float(potential_v)):
        violations.append(
            ConstraintViolation("electrochem_potential_nonfinite", "potential_v is not finite")
        )
    if ph is not None:
        numeric_ph = float(ph)
        if not math.isfinite(numeric_ph) or numeric_ph < 0.0 or numeric_ph > 14.0:
            violations.append(
                ConstraintViolation(
                    "electrochem_ph_bounds", f"pH should be within [0, 14], got {numeric_ph}"
                )
            )
    return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))


def guarded_event_rate(
    *,
    event_is_legal: bool,
    base_rate: float,
    log_rate_correction: float = 0.0,
    floor: float = 0.0,
) -> float:
    """Apply an ML log-rate correction only to legal KMC events."""

    if not bool(event_is_legal):
        return 0.0
    exponent = _bounded_exponent(float(log_rate_correction))
    return positive_rate(base_rate, floor=floor) * math.exp(exponent)


def validate_event_legality(
    event_rates: Mapping[str, float],
    event_legality: Mapping[str, bool],
) -> PhysicsConstraintReport:
    """Ensure illegal KMC events are assigned zero rate."""

    violations: list[ConstraintViolation] = []
    for event_name, is_legal in event_legality.items():
        if not is_legal and abs(float(event_rates.get(event_name, 0.0))) > 0.0:
            violations.append(
                ConstraintViolation(
                    "kmc_illegal_event_rate",
                    f"illegal event {event_name} has non-zero rate",
                )
            )
    return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))


def _thermal_energy_ev(temperature_k: float) -> float:
    temperature = float(temperature_k)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature_k must be finite and positive")
    return BOLTZMANN_EV_PER_K * temperature


def _bounded_exponent(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(700.0, max(-700.0, value))


__all__ = [
    "BOLTZMANN_EV_PER_K",
    "ConstraintViolation",
    "GuardedFallback",
    "PhysicsConstraintReport",
    "detailed_balance_reverse_rate",
    "enforce_detailed_balance",
    "guarded_scalar_correction",
    "guarded_event_rate",
    "inverse_log_rate_transform",
    "log_rate_transform",
    "normalize_site_coverages",
    "positive_rate",
    "softmax_by_site_group",
    "validate_coverage_constraints",
    "validate_detailed_balance",
    "validate_electrochem_bounds",
    "validate_event_legality",
]
