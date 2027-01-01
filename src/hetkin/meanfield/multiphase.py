#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Multi-surface-phase mean-field model (terrace + step, etc.).

A real catalyst surface hosts several structurally distinct phases (e.g.
terrace and step sites) with their own site densities and binding energies
but a shared gas phase.  ``MultiPhaseModel`` wraps one base
:class:`~hetkin.meanfield.model.MicrokineticModel` (which fixes the reaction
network and species layout) plus a list of :class:`SurfacePhase` descriptors;
the phases differ only in their species energies (binding-energy shifts) and
site densities.

The per-phase steady state is solved with ``jax.vmap`` across the phase axis
(one Newton solve per phase, all site-conserving by construction), and
aggregate quantities (area-weighted coverages, area-weighted turnover
frequencies) are provided for the composite surface.  With a single phase of
unit site fraction and zero energy shift the model reduces exactly to the
base model, which is the documented single-phase limit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field
from typing import cast

import jax
import jax.numpy as jnp

from hetkin.core import ReactionNetwork, ThermoKineticParameters

from .model import MicrokineticModel


@dataclass(frozen=True, slots=True)
class SurfacePhase:
    """One surface phase on the composite catalyst.

    Parameters
    ----------
    label:
        Phase name (e.g. ``"terrace"``, ``"step"``).
    site_fraction:
        Fraction of the total surface sites located on this phase
        (``> 0``; weights need not sum to 1, they are normalised).
    site_density:
        Site density of this phase relative to the base density
        (``None`` -> ``site_fraction`` is used as the weight).
    species_energy_shift_ev:
        Per-species binding-energy shift in eV applied to the base model's
        species energies (e.g. step sites bind adsorbates more strongly).
        Species absent from the mapping are unshifted.
    """

    label: str
    site_fraction: float = 1.0
    site_density: float | None = None
    species_energy_shift_ev: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        label = str(self.label).strip()
        if not label:
            raise ValueError("SurfacePhase label must be non-empty")
        if float(self.site_fraction) <= 0.0:
            raise ValueError(f"SurfacePhase {label!r} site_fraction must be > 0")
        if self.site_density is not None and float(self.site_density) <= 0.0:
            raise ValueError(f"SurfacePhase {label!r} site_density must be > 0")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "site_fraction", float(self.site_fraction))
        object.__setattr__(
            self,
            "species_energy_shift_ev",
            dict(self.species_energy_shift_ev),
        )


@dataclass(slots=True)
class MultiPhaseSteadyStateResult:
    """Rich steady-state container for a multi-phase surface (eager form)."""

    converged: bool
    phase_coverages: dict[str, dict[str, float]]
    averaged_coverages: dict[str, float]
    phase_residual_norms: dict[str, float]
    iterations: int
    site_occupancies: dict[str, float]


class MultiPhaseModel:
    """Composite mean-field model over several surface phases.

    The phases share the base model's reaction network, species ordering and
    gas phase; each phase carries its own species energies (base energies
    plus a per-species shift) and site density.  All per-phase solves are
    site-conserving (each phase has its own vacancy balance) and are
    vectorised with ``jax.vmap`` across the phase axis.
    """

    def __init__(
        self,
        base_model: MicrokineticModel,
        phases: Sequence[SurfacePhase],
        *,
        temperature: float | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> None:
        if not isinstance(base_model, MicrokineticModel):
            raise TypeError("base_model must be a MicrokineticModel")
        phase_list = list(phases)
        if not phase_list:
            raise ValueError("MultiPhaseModel requires at least one SurfacePhase")
        labels = [phase.label for phase in phase_list]
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate phase labels: {labels}")
        self.base_model = base_model
        self.phases = tuple(phase_list)
        self._temperature = base_model.temperature if temperature is None else float(temperature)
        self._gas_partial_pressures = base_model._coerce_gas_partial_pressures(
            gas_partial_pressures
        )
        # Runtime base parameters (thermo models applied at the solve
        # temperature); per-phase energies add the binding-energy shifts.
        self._base_parameters = base_model.build_runtime_parameters(temperature=self._temperature)
        base_energies = self._base_parameters.species_energies
        names = tuple(base_model.network.species_names)
        shifts: list[jax.Array] = []
        rows: list[jax.Array] = []
        for phase in self.phases:
            shift = jnp.asarray(
                [float(phase.species_energy_shift_ev.get(name, 0.0)) for name in names],
                dtype=float,
            )
            shifts.append(shift)
            rows.append(base_energies + shift)
        self._phase_energy_shifts: jax.Array = jnp.stack(shifts, axis=0)
        self._phase_energies: jax.Array = jnp.stack(rows, axis=0)
        densities = jnp.asarray(
            [
                (phase.site_density if phase.site_density is not None else phase.site_fraction)
                for phase in self.phases
            ],
            dtype=float,
        )
        self._site_densities = densities
        self._weights = densities / jnp.maximum(jnp.sum(densities), jnp.finfo(float).tiny)

    # ------------------------------------------------------------------
    # Phase metadata
    # ------------------------------------------------------------------

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    @property
    def phase_labels(self) -> tuple[str, ...]:
        return tuple(phase.label for phase in self.phases)

    @property
    def site_fractions(self) -> tuple[float, ...]:
        return tuple(phase.site_fraction for phase in self.phases)

    @property
    def site_densities(self) -> jax.Array:
        """Per-phase site densities (weight vector, normalised internally)."""
        return self._site_densities

    @property
    def phase_energies(self) -> jax.Array:
        """``(n_phases, n_species)`` effective species energies in eV."""
        return self._phase_energies

    @property
    def network(self) -> ReactionNetwork:
        return self.base_model.network

    def _resolved_phase_state(
        self,
        parameters: ThermoKineticParameters | None,
        temperature: float | jax.Array,
    ) -> tuple[ThermoKineticParameters, jax.Array]:
        base_params = self.base_model._resolve_kinetic_parameters(parameters, temperature)
        phase_energies = base_params.species_energies[None, :] + self._phase_energy_shifts
        return base_params, phase_energies

    def _phase_parameters(
        self,
        base_parameters: ThermoKineticParameters,
        energies_row: jax.Array,
    ) -> ThermoKineticParameters:
        return dataclasses.replace(base_parameters, species_energies=energies_row)

    # ------------------------------------------------------------------
    # Per-phase RHS (vmap across phases)
    # ------------------------------------------------------------------

    def surface_source_terms(
        self,
        theta_phases: jax.Array,
        *,
        temperature: float | jax.Array | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> jax.Array:
        """Per-phase adsorbate source terms, ``(n_phases, n_adsorbates)``.

        ``jax.vmap``'d across the phase axis: the mapped function is the base
        model's ``surface_source_terms`` with the phase's parameter set, so
        the vectorised path is the same JAX-native RHS as the single-phase
        solver and is ``jit``-compatible.
        """
        resolved_temperature = self._temperature if temperature is None else temperature
        resolved_pressures = (
            self._gas_partial_pressures if gas_partial_pressures is None else gas_partial_pressures
        )
        base_params, phase_energies = self._resolved_phase_state(parameters, resolved_temperature)
        theta = jnp.asarray(theta_phases, dtype=float)

        def rhs_for_phase(theta_row: jax.Array, energies_row: jax.Array) -> jax.Array:
            params = self._phase_parameters(base_params, energies_row)
            return self.base_model.surface_source_terms(
                theta_row,
                parameters=params,
                temperature=resolved_temperature,
                gas_partial_pressures=resolved_pressures,
            )

        return jax.vmap(rhs_for_phase)(theta, phase_energies)

    def gas_source_terms(
        self,
        theta_phases: jax.Array,
        *,
        temperature: float | jax.Array | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> jax.Array:
        """Per-phase gas source terms, ``(n_phases, n_gas)``."""
        resolved_temperature = self._temperature if temperature is None else temperature
        resolved_pressures = (
            self._gas_partial_pressures if gas_partial_pressures is None else gas_partial_pressures
        )
        base_params, phase_energies = self._resolved_phase_state(parameters, resolved_temperature)
        theta = jnp.asarray(theta_phases, dtype=float)

        def rhs_for_phase(theta_row: jax.Array, energies_row: jax.Array) -> jax.Array:
            params = self._phase_parameters(base_params, energies_row)
            return self.base_model.gas_source_terms(
                theta_row,
                parameters=params,
                temperature=resolved_temperature,
                gas_partial_pressures=resolved_pressures,
            )

        return jax.vmap(rhs_for_phase)(theta, phase_energies)

    def net_rates_array(
        self,
        theta_phases: jax.Array,
        *,
        temperature: float | jax.Array | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> jax.Array:
        """Per-phase net reaction rates, ``(n_phases, n_reactions)``."""
        resolved_temperature = self._temperature if temperature is None else temperature
        resolved_pressures = (
            self._gas_partial_pressures if gas_partial_pressures is None else gas_partial_pressures
        )
        base_params, phase_energies = self._resolved_phase_state(parameters, resolved_temperature)
        theta = jnp.asarray(theta_phases, dtype=float)

        def rates_for_phase(theta_row: jax.Array, energies_row: jax.Array) -> jax.Array:
            params = self._phase_parameters(base_params, energies_row)
            return self.base_model.net_rates_array(
                theta_row,
                parameters=params,
                temperature=resolved_temperature,
                gas_partial_pressures=resolved_pressures,
            )

        return jax.vmap(rates_for_phase)(theta, phase_energies)

    def full_coverages(self, theta_phases: jax.Array) -> jax.Array:
        """Per-phase species-aligned coverages, ``(n_phases, n_species)``."""
        theta = jnp.asarray(theta_phases, dtype=float)
        return jax.vmap(self.base_model.full_coverages)(theta)

    def site_occupancies(self, theta_phases: jax.Array) -> jax.Array:
        """Per-phase total adsorbate occupancy, ``(n_phases,)`` (each ``<= 1``)."""
        theta = jnp.asarray(theta_phases, dtype=float)
        return jnp.sum(theta, axis=1)

    # ------------------------------------------------------------------
    # Steady-state solve (vmap across phases)
    # ------------------------------------------------------------------

    def solve_steady_state_coverages(
        self,
        theta0_phases: jax.Array | None = None,
        *,
        temperature: float | jax.Array | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        max_iterations: int = 64,
        tolerance: float = 1.0e-10,
        solver_method: str = "newton",
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Per-phase steady-state coverages, ``(n_phases, n_adsorbates)``.

        The per-phase Newton solve is ``jax.vmap``'d across the phase axis
        (the traced ``lax.while_loop`` path of the base solver), so a single
        call solves all phases and returns ``(thetas, iterations, converged,
        residual_norms)``.  Each phase's coverage is site-conserving
        (``sum <= 1``) by the base model's projection.
        """
        resolved_temperature = self._temperature if temperature is None else temperature
        resolved_pressures = (
            self._gas_partial_pressures if gas_partial_pressures is None else gas_partial_pressures
        )
        base_params, phase_energies = self._resolved_phase_state(parameters, resolved_temperature)
        if theta0_phases is None:
            default_theta = self.base_model._coerce_adsorbate_coverages(None)
            theta0 = jnp.repeat(default_theta[None, :], self.n_phases, axis=0)
        else:
            theta0 = jnp.asarray(theta0_phases, dtype=float)

        def solve_phase(
            theta0_row: jax.Array, energies_row: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            params = self._phase_parameters(base_params, energies_row)
            theta, iterations, converged, residual_norm, _method = (
                self.base_model._solve_steady_state_coverages_with_iterations(
                    initial_guess=theta0_row,
                    parameters=params,
                    temperature=resolved_temperature,
                    gas_partial_pressures=resolved_pressures,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                    solver_method=solver_method,
                    pressure_mode="isobaric",
                )
            )
            # ``jax.vmap`` always traces the mapped body, so every element is a
            # traced array here; narrow the base solver's eager-vs-traced union
            # at this boundary.
            return (
                theta,
                cast(jax.Array, iterations),
                cast(jax.Array, converged),
                cast(jax.Array, residual_norm),
            )

        return jax.vmap(solve_phase)(theta0, phase_energies)

    def solve_steady_state(
        self,
        theta0_phases: jax.Array | None = None,
        *,
        temperature: float | jax.Array | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        max_iterations: int = 64,
        tolerance: float = 1.0e-10,
        solver_method: str = "newton",
    ) -> MultiPhaseSteadyStateResult:
        """Rich eager steady-state result for the composite surface.

        Returns per-phase coverages keyed by phase label, the
        density-weighted average coverages, per-phase residual norms and
        site occupancies.  Eager-only (float conversions); the vectorised
        form is :meth:`solve_steady_state_coverages`.
        """
        thetas, iterations, converged, norms = self.solve_steady_state_coverages(
            theta0_phases=theta0_phases,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            parameters=parameters,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
        )
        names = tuple(self.base_model.network.species_names)
        surface_names = tuple(names[idx] for idx in self.base_model.network.surface_indices)
        full = self.full_coverages(thetas)
        weighted = self.area_averaged_coverages(thetas)
        return MultiPhaseSteadyStateResult(
            converged=bool(jnp.all(converged)),
            phase_coverages={
                phase.label: {
                    name: float(full[phase_index, names.index(name)]) for name in surface_names
                }
                for phase_index, phase in enumerate(self.phases)
            },
            averaged_coverages={name: float(weighted[names.index(name)]) for name in surface_names},
            phase_residual_norms={
                phase.label: float(norms[phase_index])
                for phase_index, phase in enumerate(self.phases)
            },
            iterations=int(jnp.max(iterations)),
            site_occupancies={
                phase.label: float(self.site_occupancies(thetas)[phase_index])
                for phase_index, phase in enumerate(self.phases)
            },
        )

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    def area_averaged_coverages(self, theta_phases: jax.Array) -> jax.Array:
        """Site-density-weighted average coverages, ``(n_species,)``."""
        theta = jnp.asarray(theta_phases, dtype=float)
        full = self.full_coverages(theta)
        return self._weights @ full

    def overall_turnover_frequencies(
        self,
        theta_phases: jax.Array,
        *,
        temperature: float | jax.Array | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> dict[str, float]:
        """Area-weighted TOF per gas species over the composite surface.

        The per-phase TOF is computed from that phase's own parameters; the
        reported value is the site-density-weighted average, i.e. the TOF of
        the composite catalyst per total site.
        """
        resolved_temperature = self._temperature if temperature is None else temperature
        resolved_pressures = (
            self._gas_partial_pressures if gas_partial_pressures is None else gas_partial_pressures
        )
        base_params, phase_energies = self._resolved_phase_state(parameters, resolved_temperature)
        theta = jnp.asarray(theta_phases, dtype=float)
        gas_indices = jnp.asarray(self.base_model.network.gas_indices, dtype=int)
        stoich = self.base_model.network.stoichiometric_matrix

        def tof_for_phase(theta_row: jax.Array, energies_row: jax.Array) -> jax.Array:
            params = self._phase_parameters(base_params, energies_row)
            rates = self.base_model.net_rates_array(
                theta_row,
                parameters=params,
                temperature=resolved_temperature,
                gas_partial_pressures=resolved_pressures,
            )
            return stoich[jnp.asarray(gas_indices), :] @ rates

        per_phase = jax.vmap(tof_for_phase)(theta, phase_energies)
        weighted = self._weights @ per_phase
        return {
            name: float(weighted[index]) for index, name in enumerate(self.base_model.gas_species)
        }
