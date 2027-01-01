"""Electrochemical barrier helpers with explicit potential semantics.

The helpers in this module use electron-volts for molecular free energies and
volts for electrode potentials. ``electron_count > 0`` denotes a cathodic
forward reaction that consumes electrons. Consequently a negative overpotential
lowers its Butler--Volmer forward barrier.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from hetkin.core.thermo import BARRIER_SMOOTH_TAU_EV
from hetkin.core.units import K_B_EV


def smooth_max2(a: jax.Array, b: jax.Array) -> jax.Array:
    """C-infinity smooth ``max(a, b)`` on the shared barrier envelope scale.

    ``tau * logsumexp(a/tau, b/tau)`` with ``tau = BARRIER_SMOOTH_TAU_EV``
    (1 meV), evaluated through :func:`jax.numpy.logaddexp` so the interior
    max-subtraction makes it overflow-safe.  Far from the crossing point
    (``|a - b| >~ 40 tau``) this is bit-for-bit the plain ``max``; the largest
    deviation anywhere is ``tau * ln(2) ~ 0.69 meV``.
    """
    return BARRIER_SMOOTH_TAU_EV * jnp.logaddexp(
        jnp.asarray(a, dtype=float) / BARRIER_SMOOTH_TAU_EV,
        jnp.asarray(b, dtype=float) / BARRIER_SMOOTH_TAU_EV,
    )


def smooth_max3(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    """C-infinity smooth ``max(a, b, c)``: ``tau * logsumexp(a/tau, b/tau, c/tau)``.

    Overflow-safe (nested :func:`jax.numpy.logaddexp`, interior max-subtraction).
    Always ``>= max(a, b, c)`` for finite inputs; the largest deviation is
    ``tau * ln(3) ~ 1.10 meV``.  This is the same envelope the elementary-step
    side uses for ``barrier_floor_policy="smooth_thermo"``.
    """
    tau = BARRIER_SMOOTH_TAU_EV
    inner = jnp.logaddexp(jnp.asarray(b, dtype=float) / tau, jnp.asarray(c, dtype=float) / tau)
    return tau * jnp.logaddexp(jnp.asarray(a, dtype=float) / tau, inner)


@dataclass(frozen=True, slots=True)
class ElectrochemicalState:
    """Electrochemical conditions presented to a barrier provider.

    ``applied_potential_v`` is the externally controlled potential.
    ``interfacial_potential_v`` is the local electrode/electrolyte potential
    after effects such as uncompensated resistance. ``equilibrium_potential_v``
    must use the same named ``reference_scale``; their difference is the
    overpotential used by electron-transfer kinetics.
    """

    applied_potential_v: float | jax.Array
    interfacial_potential_v: float | jax.Array
    equilibrium_potential_v: float | jax.Array
    temperature_k: float | jax.Array
    ph: float | jax.Array = 0.0
    reference_scale: str = "SHE"
    coverages: Mapping[str, float | jax.Array] | None = None

    def __post_init__(self) -> None:
        if not self.reference_scale.strip():
            raise ValueError("reference_scale must be a non-empty name")

    @property
    def overpotential_v(self) -> jax.Array:
        """Local overpotential ``U_interfacial - U_equilibrium`` in V."""

        return jnp.asarray(self.interfacial_potential_v) - jnp.asarray(self.equilibrium_potential_v)


@runtime_checkable
class ElectrochemicalBarrierProvider(Protocol):
    """Protocol for potential-, pH-, and coverage-dependent forward barriers.

    Implementations return only the forward activation free energy. Reversible
    rates should be constructed with :func:`reversible_rate_path`, which derives
    the reverse rate from the reaction free energy instead of accepting an
    independently fitted reverse barrier.
    """

    def forward_barrier_ev(self, state: ElectrochemicalState) -> jax.Array:
        """Return the forward activation free energy in eV."""


@dataclass(frozen=True, slots=True)
class ButlerVolmerBarrierProvider:
    """Linear Butler--Volmer/CHE-style forward barrier model.

    Coverage coefficients are in eV per unit fractional coverage. The optional
    pH coefficient is in eV per pH unit and is intentionally explicit because
    proton stoichiometry and reference-scale conversions are model-specific.
    """

    barrier_at_equilibrium_ev: float
    electron_count: int = 1
    transfer_coefficient: float = 0.5
    reference_ph: float = 0.0
    ph_coefficient_ev_per_ph: float = 0.0
    coverage_coefficients_ev: Mapping[str, float] | None = None
    minimum_barrier_ev: float = 0.0

    def __post_init__(self) -> None:
        if self.electron_count < 0:
            raise ValueError("electron_count must be non-negative")
        if not 0.0 <= self.transfer_coefficient <= 1.0:
            raise ValueError("transfer_coefficient must be between 0 and 1")
        if self.minimum_barrier_ev < 0.0:
            raise ValueError("minimum_barrier_ev must be non-negative")

    def forward_barrier_ev(self, state: ElectrochemicalState) -> jax.Array:
        barrier = jnp.asarray(self.barrier_at_equilibrium_ev, dtype=float)
        barrier = barrier + self.transfer_coefficient * self.electron_count * (
            state.overpotential_v
        )
        barrier = barrier + self.ph_coefficient_ev_per_ph * (
            jnp.asarray(state.ph, dtype=float) - self.reference_ph
        )
        if self.coverage_coefficients_ev:
            coverages = state.coverages or {}
            for species, coefficient in self.coverage_coefficients_ev.items():
                barrier = barrier + float(coefficient) * jnp.asarray(
                    coverages.get(species, 0.0), dtype=float
                )
        return smooth_max2(barrier, jnp.asarray(self.minimum_barrier_ev, dtype=float))


@dataclass(frozen=True, slots=True)
class DetailedBalanceDiagnostic:
    """Numerical detailed-balance check for one reversible rate path."""

    equilibrium_constant: jax.Array
    kinetic_ratio: jax.Array
    log_ratio_error: jax.Array
    satisfied: jax.Array
    tolerance: float
    overflow_detected: jax.Array = field(default_factory=lambda: jnp.asarray(False))
    underflow_detected: jax.Array = field(default_factory=lambda: jnp.asarray(False))


@dataclass(frozen=True, slots=True)
class ReversibleRatePath:
    """Forward barrier and thermodynamically constrained reversible rates."""

    forward_barrier_ev: jax.Array
    reaction_free_energy_ev: jax.Array
    forward_rate_constant: jax.Array
    reverse_rate_constant: jax.Array
    diagnostic: DetailedBalanceDiagnostic


def _bounded_exp(log_value: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exponentiate with finite saturation and overflow/underflow flags."""
    limits = jnp.finfo(log_value.dtype)
    log_maximum = jnp.log(jnp.asarray(limits.max, dtype=log_value.dtype))
    log_minimum = jnp.log(jnp.asarray(limits.tiny, dtype=log_value.dtype))
    overflow = log_value > log_maximum
    underflow = log_value < log_minimum
    value = jnp.where(
        overflow,
        jnp.asarray(limits.max, dtype=log_value.dtype),
        jnp.where(
            underflow,
            jnp.asarray(limits.tiny, dtype=log_value.dtype),
            jnp.exp(log_value),
        ),
    )
    return value, overflow, underflow


def reversible_rate_path(
    provider: ElectrochemicalBarrierProvider,
    state: ElectrochemicalState,
    *,
    reaction_free_energy_ev: float | jax.Array,
    prefactor_per_s: float | jax.Array,
    detailed_balance_tolerance: float = 1.0e-10,
) -> ReversibleRatePath:
    """Build a reversible rate pair from one forward barrier and ``Delta G``.

    ``K_eq = exp(-Delta G / k_B T)`` and ``k_reverse = k_forward / K_eq``.
    This construction deliberately has no independently adjustable reverse
    barrier or reverse prefactor.
    """

    temperature = jnp.asarray(state.temperature_k, dtype=float)
    prefactor = jnp.asarray(prefactor_per_s, dtype=float)
    if not isinstance(temperature, jax.core.Tracer):
        if bool(jnp.any(~jnp.isfinite(temperature))):
            raise ValueError("temperature_k must be finite")
        if bool(jnp.any(temperature <= 0.0)):
            raise ValueError("temperature_k must be positive")
    if not isinstance(prefactor, jax.core.Tracer):
        if bool(jnp.any(~jnp.isfinite(prefactor))):
            raise ValueError("prefactor_per_s must be finite")
        if bool(jnp.any(prefactor <= 0.0)):
            raise ValueError("prefactor_per_s must be positive")
    if detailed_balance_tolerance <= 0.0:
        raise ValueError("detailed_balance_tolerance must be positive")
    barrier = jnp.asarray(provider.forward_barrier_ev(state), dtype=float)
    delta_g = jnp.asarray(reaction_free_energy_ev, dtype=float)
    if not isinstance(barrier, jax.core.Tracer) and bool(jnp.any(~jnp.isfinite(barrier))):
        raise ValueError("forward barrier must be finite")
    if not isinstance(delta_g, jax.core.Tracer) and bool(jnp.any(~jnp.isfinite(delta_g))):
        raise ValueError("reaction_free_energy_ev must be finite")
    kbt = K_B_EV * temperature
    log_forward = jnp.log(prefactor) - barrier / kbt
    log_equilibrium = -delta_g / kbt
    log_reverse = log_forward - log_equilibrium
    forward, forward_overflow, forward_underflow = _bounded_exp(log_forward)
    reverse, reverse_overflow, reverse_underflow = _bounded_exp(log_reverse)
    equilibrium, equilibrium_overflow, equilibrium_underflow = _bounded_exp(log_equilibrium)
    log_kinetic_ratio = log_forward - log_reverse
    kinetic_ratio, ratio_overflow, ratio_underflow = _bounded_exp(log_kinetic_ratio)
    overflow = forward_overflow | reverse_overflow | equilibrium_overflow | ratio_overflow
    underflow = forward_underflow | reverse_underflow | equilibrium_underflow | ratio_underflow
    log_error = jnp.abs(log_kinetic_ratio - log_equilibrium)
    diagnostic = DetailedBalanceDiagnostic(
        equilibrium_constant=equilibrium,
        kinetic_ratio=kinetic_ratio,
        log_ratio_error=log_error,
        satisfied=(log_error <= detailed_balance_tolerance) & ~overflow & ~underflow,
        tolerance=float(detailed_balance_tolerance),
        overflow_detected=overflow,
        underflow_detected=underflow,
    )
    return ReversibleRatePath(
        forward_barrier_ev=barrier,
        reaction_free_energy_ev=delta_g,
        forward_rate_constant=forward,
        reverse_rate_constant=reverse,
        diagnostic=diagnostic,
    )
