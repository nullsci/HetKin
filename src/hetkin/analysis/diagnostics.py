#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Closed-form per-reaction thermodynamic and rate diagnostics.

Evaluates, for every elementary step at a given coverage state (no
steady-state solve required): forward/reverse/equilibrium rate constants,
forward/reverse/net rates, the partial equilibrium index, and the reaction
enthalpy / entropy / free energy change.  All quantities are closed-form
functions of the Arrhenius parameters and coverage, evaluated under
``jax.jit``; coverage coupling is included through the coverage-dependent
barriers.

Sign conventions (Arrhenius form ``k = A T^n exp(-E/kT)``):

    K_c        = k_f / k_r
    G_rxn      = -kT ln K_c                       (standard free energy change)
    H_rxn      = (E_f - E_r) + kT (n_f - n_r)     (van 't Hoff, kT^2 d ln K_c/dT)
    S_rxn      = (H_rxn - G_rxn) / T

so ``G_rxn = H_rxn - T S_rxn`` holds by construction for reversible steps.
Irreversible steps carry ``None`` in the reverse-derived fields.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp

from hetkin.core import (
    activation_barriers,
    arrhenius_rate_constants,
    reverse_activation_barriers,
    reverse_arrhenius_rate_constants,
)
from hetkin.core.units import K_B_EV

from .sensitivity import _resolve_runtime_parameters, _resolve_temperature

if TYPE_CHECKING:
    from hetkin.core import ThermoKineticParameters
    from hetkin.meanfield.model import MicrokineticModel

_NAN = float("nan")


@dataclass(frozen=True, slots=True)
class ReactionDiagnostics:
    """Per-reaction rate and thermodynamic diagnostics at one operating point."""

    temperature_k: float
    labels: tuple[str, ...]
    forward_rate_constants: tuple[float, ...]
    reverse_rate_constants: tuple[float | None, ...]
    equilibrium_constants: tuple[float | None, ...]
    forward_rates: tuple[float, ...]
    reverse_rates: tuple[float, ...]
    net_rates: tuple[float, ...]
    partial_equilibrium_indices: tuple[float | None, ...]
    reaction_enthalpies: tuple[float | None, ...]
    reaction_entropies: tuple[float | None, ...]
    reaction_free_energies: tuple[float | None, ...]

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly dict mirroring ``rate_constant_diagnostics`` style."""
        return {
            "temperature_k": self.temperature_k,
            "reaction_labels": list(self.labels),
            "rates": {
                label: {
                    "kf": kf,
                    "kr": kr,
                    "kc": kc,
                    "forward_rate": rf,
                    "reverse_rate": rr,
                    "net_rate": net,
                    "partial_equilibrium_index": pei,
                    "h_rxn_eV": h_rxn,
                    "s_rxn_eV_per_K": s_rxn,
                    "g_rxn_eV": g_rxn,
                }
                for label, kf, kr, kc, rf, rr, net, pei, h_rxn, s_rxn, g_rxn in zip(
                    self.labels,
                    self.forward_rate_constants,
                    self.reverse_rate_constants,
                    self.equilibrium_constants,
                    self.forward_rates,
                    self.reverse_rates,
                    self.net_rates,
                    self.partial_equilibrium_indices,
                    self.reaction_enthalpies,
                    self.reaction_entropies,
                    self.reaction_free_energies,
                    strict=True,
                )
            },
        }


def _default_coverages(model: MicrokineticModel) -> jax.Array:
    """Uniform default adsorbate coverages matching the model's own default."""
    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float)
    return jnp.full((model.n_adsorbates,), 0.05 / model.n_adsorbates, dtype=float)


def _coerce_coverages(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array | None,
) -> jax.Array:
    if coverages is None:
        return _default_coverages(model)
    if isinstance(coverages, Mapping):
        return jnp.asarray(
            [
                float(coverages.get(model.network.species_names[idx], 0.0))
                for idx in model.adsorbate_indices
            ],
            dtype=float,
        )
    return jnp.asarray(coverages, dtype=float)


def _diagnostics_kernel(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    coverages_full: jax.Array,
    activities: jax.Array,
    temperature: float,
) -> tuple[jax.Array, ...]:
    """JIT-friendly closed-form kernel (network captured as static closure)."""
    network = model.network
    kf = arrhenius_rate_constants(
        network, parameters, temperature=temperature, coverages=coverages_full
    )
    kr = reverse_arrhenius_rate_constants(
        network, parameters, temperature=temperature, coverages=coverages_full
    )
    e_f = activation_barriers(
        network,
        parameters,
        coverages_full,
        temperature=temperature,
    )
    e_r = reverse_activation_barriers(
        network,
        parameters,
        coverages_full,
        temperature=temperature,
    )
    reversible = jnp.asarray(network.reversible_mask)

    log_activity = jnp.log(jnp.maximum(activities, 1.0e-300))
    reactant_activity = jnp.exp(network.reactant_matrix.T @ log_activity)
    product_activity = jnp.exp(network.product_matrix.T @ log_activity)
    forward = kf * reactant_activity
    reverse = kr * product_activity
    net = forward - reverse

    kc = jnp.where(
        (reversible > 0.0) & (kr > 0.0),
        kf / jnp.where(kr > 0.0, kr, 1.0),
        _NAN,
    )
    pei = jnp.where(
        forward > 1.0e-300,
        net / jnp.where(forward > 1.0e-300, forward, 1.0),
        _NAN,
    )

    kT = K_B_EV * temperature
    g_rxn = -kT * jnp.log(kc)
    n_f = cast(jax.Array, parameters.forward_temperature_exponent)
    n_r = cast(jax.Array, parameters.reverse_temperature_exponent)
    explicit_reverse = jnp.isfinite(cast(jax.Array, parameters.reverse_activation_energy))
    h_explicit = (e_f - e_r) + kT * (n_f - n_r)
    h_rxn = jnp.where(explicit_reverse, h_explicit, g_rxn)
    s_rxn = (h_rxn - g_rxn) / temperature
    h_rxn = jnp.where(reversible > 0.0, h_rxn, _NAN)
    s_rxn = jnp.where(reversible > 0.0, s_rxn, _NAN)
    return kf, kr, kc, forward, reverse, net, pei, h_rxn, s_rxn, g_rxn


def _finite_or_none(value: float) -> float | None:
    if jnp.isnan(value):
        return None
    return float(value)


def reaction_diagnostics(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
) -> ReactionDiagnostics:
    """Closed-form per-reaction diagnostics at a coverage state (no solve).

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    parameters:
        Optional runtime parameters; defaults to ``model.build_runtime_parameters``.
    temperature:
        Overrides the model temperature (K).
    gas_partial_pressures:
        Overrides the gas partial pressures (bar).
    coverages:
        Adsorbate coverages at which to evaluate (mapping, sequence aligned to
        ``model.adsorbate_indices``, or array).  Defaults to the model's
        uniform default coverages; pass steady-state coverages for diagnostics
        at the operating point.

    Returns
    -------
    ReactionDiagnostics
        Per-reaction constants, rates, partial equilibrium indices, and
        H_rxn / S_rxn / G_rxn.  Reverse-derived fields are ``None`` for
        irreversible steps.
    """

    temperature = _resolve_temperature(model, temperature)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    theta_ads = _coerce_coverages(model, coverages)
    coverages_full = model.full_coverages(theta_ads)
    activities = model.activity_vector(theta_ads, gas_partial_pressures=gas_partial_pressures)

    # The kernel captures only the static model; all runtime quantities are
    # explicit arguments, so repeated calls on one model reuse the compiled
    # kernel instead of recompiling on every call.
    kernel = getattr(model, "_diagnostics_kernel_jit", None)
    if kernel is None:
        kernel = jax.jit(
            lambda params, cov, act, T: _diagnostics_kernel(model, params, cov, act, T)
        )
        model._diagnostics_kernel_jit = kernel
    arrays = kernel(parameters, coverages_full, activities, float(temperature))

    labels = tuple(model.network.reaction_labels)
    reversible = jnp.asarray(model.network.reversible_mask)

    return ReactionDiagnostics(
        temperature_k=float(temperature),
        labels=labels,
        forward_rate_constants=tuple(float(v) for v in arrays[0]),
        reverse_rate_constants=tuple(
            float(v) if float(reversible[i]) > 0.0 else None for i, v in enumerate(arrays[1])
        ),
        equilibrium_constants=tuple(_finite_or_none(float(v)) for v in arrays[2]),
        forward_rates=tuple(float(v) for v in arrays[3]),
        reverse_rates=tuple(float(v) for v in arrays[4]),
        net_rates=tuple(float(v) for v in arrays[5]),
        partial_equilibrium_indices=tuple(_finite_or_none(float(v)) for v in arrays[6]),
        reaction_enthalpies=tuple(_finite_or_none(float(v)) for v in arrays[7]),
        reaction_entropies=tuple(_finite_or_none(float(v)) for v in arrays[8]),
        reaction_free_energies=tuple(_finite_or_none(float(v)) for v in arrays[9]),
    )
