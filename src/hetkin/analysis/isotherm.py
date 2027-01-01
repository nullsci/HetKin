#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Adsorption-isotherm workflows for mean-field models.

Two complementary definitions of an isotherm (equilibrium coverage vs
pressure) are provided:

* ``kinetic_isotherm`` — the steady-state coverage of the microkinetic
  model, solved per pressure point with the canonical mean-field solver and
  vectorised with ``jax.vmap`` across the pressure axis.  For reversible
  adsorption without surface reaction the kinetic steady state equals the
  thermodynamic equilibrium coverage, so the two modes agree (the
  documented consistency property tested in the suite).
* ``thermodynamic_isotherm`` — the closed-form Langmuir isotherm built from
  the model's own adsorption equilibrium constants
  (``Keq = kf/kr`` of the unique adsorption step per adsorbate), evaluated
  analytically per pressure point (also ``jax.vmap``'d).

Both consume the canonical ``MicrokineticModel`` surface, so any model
produced through the schema -> compile -> execution pipeline can be swept.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from hetkin.core import ThermoKineticParameters
    from hetkin.meanfield.model import MicrokineticModel


@dataclass(frozen=True, slots=True)
class IsothermResult:
    """Equilibrium/steady-state coverage vs pressure for one gas species.

    ``coverages`` has shape ``(n_pressures, n_adsorbates)`` aligned with
    ``adsorbate_species`` (the model's adsorbate ordering).
    """

    pressures_bar: jax.Array
    coverages: jax.Array
    adsorbate_species: tuple[str, ...]
    mode: str
    temperature_k: float
    target_gas: str
    converged: jax.Array | None = None
    residual_norms: jax.Array | None = None


def _resolve_target_gas(model: MicrokineticModel, target_gas: str | None) -> str:
    if target_gas is None:
        if not model.gas_species:
            raise ValueError("isotherm requires a gas species (model has none)")
        return cast(str, model.gas_species[0])
    if target_gas not in model.gas_species:
        raise ValueError(
            f"target_gas {target_gas!r} not in model gas species {list(model.gas_species)}"
        )
    return target_gas


def _pressure_rows(
    model: MicrokineticModel,
    pressures_bar: jax.Array,
    target_gas: str,
    fixed_pressures: Mapping[str, float] | None,
) -> jax.Array:
    """Build the ``(n_pressures, n_gas)`` partial-pressure matrix.

    The model's configured partial pressures (from ``gas_composition`` and
    ``pressure_bar``, or an explicit array) form the background; the swept
    species is overwritten with the pressure axis; ``fixed_pressures``
    overrides additional species.
    """
    base = model._coerce_gas_partial_pressures(None)
    if fixed_pressures:
        for name, value in fixed_pressures.items():
            if name not in model.gas_species:
                raise ValueError(f"fixed_pressures species {name!r} not in gas species")
            base = base.at[model.gas_species.index(name)].set(float(value))
    target_index = model.gas_species.index(target_gas)
    return cast(
        jax.Array,
        jax.vmap(lambda p: base.at[target_index].set(p))(jnp.asarray(pressures_bar, dtype=float)),
    )


def kinetic_isotherm(
    model: MicrokineticModel,
    pressures_bar: Sequence[float] | jax.Array,
    *,
    target_gas: str | None = None,
    temperature: float | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    fixed_pressures: Mapping[str, float] | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-8,
    solver_method: str = "newton",
) -> IsothermResult:
    """Steady-state coverage vs pressure, ``jax.vmap``'d over pressures.

    Each pressure point runs the canonical mean-field steady-state solve
    (the same path ``run()`` uses); the pressure axis is vectorised so the
    whole sweep is a single traced computation.  ``target_gas`` is the swept
    species; all other gas partial pressures stay at the model's configured
    values (plus ``fixed_pressures`` overrides).
    """
    target = _resolve_target_gas(model, target_gas)
    pressures = jnp.asarray(pressures_bar, dtype=float)
    pressure_rows = _pressure_rows(model, pressures, target, fixed_pressures)
    resolved_temperature = model.temperature if temperature is None else temperature
    if model.n_adsorbates == 0:
        empty = jnp.zeros((pressures.shape[0], 0), dtype=float)
        return IsothermResult(
            pressures_bar=pressures,
            coverages=empty,
            adsorbate_species=(),
            mode="kinetic",
            temperature_k=float(resolved_temperature),
            target_gas=target,
            converged=jnp.ones((pressures.shape[0],), dtype=bool),
            residual_norms=jnp.zeros((pressures.shape[0],), dtype=float),
        )

    def solve_at(pressure_row: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        theta, status = model.solve_steady_state_coverages_with_status(
            parameters=parameters,
            temperature=resolved_temperature,
            gas_partial_pressures=pressure_row,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode="isobaric",
        )
        return (
            theta,
            jnp.asarray(status.converged, dtype=bool),
            jnp.asarray(
                jnp.nan if status.residual_norm is None else status.residual_norm,
                dtype=float,
            ),
        )

    coverages, converged, residual_norms = jax.vmap(solve_at)(pressure_rows)
    return IsothermResult(
        pressures_bar=pressures,
        coverages=coverages,
        adsorbate_species=tuple(
            model.network.species_names[idx] for idx in model.adsorbate_indices
        ),
        mode="kinetic",
        temperature_k=float(resolved_temperature),
        target_gas=target,
        converged=converged,
        residual_norms=residual_norms,
    )


def adsorption_equilibrium_constants(
    model: MicrokineticModel,
    *,
    temperature: float | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
) -> tuple[jax.Array, tuple[int, ...]]:
    """Per-adsorbate adsorption ``Keq = kf/kr`` and its gas species position.

    The unique adsorption step of each adsorbate is identified from the
    network stoichiometry: one step that produces the adsorbate
    (``stoich[adsorbate] = +1``), consumes a site and consumes exactly one
    gas species.  Returns ``(keq, gas_positions)`` aligned with the model's
    adsorbate ordering, where each ``gas_positions[i]`` is the position of
    the consumed gas in ``model.gas_species`` (i.e. the index to use when
    indexing a ``(n_gas,)`` partial-pressure vector).  ``keq`` is a
    ``(n_adsorbates,)`` array evaluated at zero coverage.
    """
    resolved_temperature = model.temperature if temperature is None else temperature
    theta_zero = jnp.zeros((model.n_adsorbates,), dtype=float)
    forward = model.forward_rate_constants_array(
        theta_zero, parameters=parameters, temperature=resolved_temperature
    )
    reverse = model.reverse_rate_constants_array(
        theta_zero, parameters=parameters, temperature=resolved_temperature
    )
    stoich = model.network.stoichiometric_matrix
    site_indices = set(model.site_indices)
    gas_species_names = list(model.gas_species)
    gas_indices_list = list(model.network.gas_indices)
    keq_values: list[float] = []
    gas_positions_per_adsorbate: list[int] = []
    for adsorbate_index in model.adsorbate_indices:
        candidates: list[tuple[int, int]] = []
        for reaction_index in range(model.network.n_reactions):
            column = stoich[:, reaction_index]
            if float(column[adsorbate_index]) != 1.0:
                continue
            consumes_site = any(float(column[site]) < 0.0 for site in site_indices)
            consumed_gases = [
                gas_index for gas_index in gas_indices_list if float(column[gas_index]) < 0.0
            ]
            if consumes_site and len(consumed_gases) == 1 and float(reverse[reaction_index]) > 0:
                candidates.append((reaction_index, consumed_gases[0]))
        if len(candidates) != 1:
            labels = tuple(model.network.reaction_labels[index] for index, _ in candidates)
            raise ValueError(
                "thermodynamic isotherm requires exactly one adsorption step per "
                f"adsorbate; adsorbate {model.network.species_names[adsorbate_index]!r} "
                f"has {len(candidates)} candidate steps {labels}"
            )
        reaction_index, gas_index = candidates[0]
        keq_values.append(float(forward[reaction_index]) / float(reverse[reaction_index]))
        gas_positions_per_adsorbate.append(
            gas_species_names.index(model.network.species_names[gas_index])
        )
    return (
        jnp.asarray(keq_values, dtype=float),
        tuple(gas_positions_per_adsorbate),
    )


def thermodynamic_isotherm(
    model: MicrokineticModel,
    pressures_bar: Sequence[float] | jax.Array,
    *,
    target_gas: str | None = None,
    temperature: float | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    fixed_pressures: Mapping[str, float] | None = None,
) -> IsothermResult:
    """Closed-form Langmuir isotherm from the model's adsorption ``Keq``.

    For each pressure point the equilibrium coverage is

        theta_i = K_i p_i / (1 + sum_j K_j p_j)   (per site group),

    with ``K_i`` the adsorption equilibrium constant of adsorbate ``i``
    (``kf/kr`` of its unique adsorption step) and ``p_i`` the partial
    pressure of the gas it adsorbs from.  Multi-site-group models are
    handled group-wise.  ``jax.vmap``'d across pressures.
    """
    target = _resolve_target_gas(model, target_gas)
    pressures = jnp.asarray(pressures_bar, dtype=float)
    pressure_rows = _pressure_rows(model, pressures, target, fixed_pressures)
    resolved_temperature = model.temperature if temperature is None else temperature
    if model.n_adsorbates == 0:
        return kinetic_isotherm(
            model,
            pressures,
            target_gas=target,
            temperature=temperature,
            parameters=parameters,
            fixed_pressures=fixed_pressures,
            solver_method="newton",
        )
    keq, gas_indices = adsorption_equilibrium_constants(
        model, temperature=resolved_temperature, parameters=parameters
    )
    group_ids = model._adsorbate_group_ids
    n_groups = max(len(model._site_group_site_indices), 1)

    def coverage_at(pressure_row: jax.Array) -> jax.Array:
        adsorbate_pressures = pressure_row[jnp.asarray(gas_indices, dtype=int)]
        theta = jnp.zeros((model.n_adsorbates,), dtype=float)
        for group in range(n_groups):
            mask = group_ids == group
            keq_pressure = keq * adsorbate_pressures
            denominator = 1.0 + jnp.sum(jnp.where(mask, keq_pressure, 0.0))
            theta = jnp.where(mask, keq_pressure / denominator, theta)
        return theta

    coverages = jax.vmap(coverage_at)(pressure_rows)
    return IsothermResult(
        pressures_bar=pressures,
        coverages=coverages,
        adsorbate_species=tuple(
            model.network.species_names[idx] for idx in model.adsorbate_indices
        ),
        mode="thermodynamic",
        temperature_k=float(resolved_temperature),
        target_gas=target,
        converged=None,
        residual_norms=None,
    )


def compute_isotherm(
    model: MicrokineticModel,
    pressures_bar: Sequence[float] | jax.Array,
    *,
    target_gas: str | None = None,
    mode: str = "kinetic",
    temperature: float | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    fixed_pressures: Mapping[str, float] | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-8,
    solver_method: str = "newton",
) -> IsothermResult:
    """Isotherm workflow dispatcher.

    ``mode="kinetic"`` (default) solves the steady state per pressure point;
    ``mode="thermodynamic"`` evaluates the closed-form Langmuir isotherm
    from the model's adsorption equilibrium constants.  Both are
    ``jax.vmap``'d across the pressure axis.
    """
    if mode == "thermodynamic":
        return thermodynamic_isotherm(
            model,
            pressures_bar,
            target_gas=target_gas,
            temperature=temperature,
            parameters=parameters,
            fixed_pressures=fixed_pressures,
        )
    if mode == "kinetic":
        return kinetic_isotherm(
            model,
            pressures_bar,
            target_gas=target_gas,
            temperature=temperature,
            parameters=parameters,
            fixed_pressures=fixed_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
        )
    raise ValueError(f"mode must be 'kinetic' or 'thermodynamic' (got {mode!r})")


def langmuir_isotherm(
    pressures_bar: Sequence[float] | jax.Array,
    equilibrium_constant: float,
) -> jax.Array:
    """Single-adsorbate Langmuir coverage ``theta = K p / (1 + K p)``.

    Pure analytic helper used as the reference for validating the model
    isotherms; ``equilibrium_constant`` is the adsorption ``Keq`` in
    bar^-1.
    """
    pressures = jnp.asarray(pressures_bar, dtype=float)
    kp = float(equilibrium_constant) * pressures
    return kp / (1.0 + kp)
