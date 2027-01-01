#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: JAX-native mean-field microkinetic core.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import logging
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import (
    Reaction,
    ReactionNetwork,
    Species,
    SpeciesRole,
    SteadyStateResult,
    ThermoKineticParameters,
    arrhenius_rate_constants,
    build_reaction_network,
    reverse_arrhenius_rate_constants,
)
from hetkin.core._cache import BoundedIdentityCache
from hetkin.core.energies import (
    element_amounts_to_species_amounts,
    formula_element_counts,
    formula_element_order,
)
from hetkin.core.thermo import dynamic_species_corrections

from . import _batch_solvers, _steady_solvers, _transient_solvers
from ._log_ratio_solver import smooth_positive_part
from ._types import (
    _DIFFRAX_ATOL as _DIFFRAX_ATOL,
    _DIFFRAX_MAX_STEPS as _DIFFRAX_MAX_STEPS,
    _DIFFRAX_RTOL as _DIFFRAX_RTOL,
    _EPS as _EPS,
    _NUMBERS_DEFAULT_RCOND as _NUMBERS_DEFAULT_RCOND,
    _NUMBERS_EXP_X_CAP as _NUMBERS_EXP_X_CAP,
    _NUMBERS_INITIAL_THETA_FLOOR as _NUMBERS_INITIAL_THETA_FLOOR,
    _NUMBERS_SOLVER_METHODS as _NUMBERS_SOLVER_METHODS,
    _NUMBERS_X_NORM_CAP as _NUMBERS_X_NORM_CAP,
    _ODE_FALLBACK_FINAL_TIMES as _ODE_FALLBACK_FINAL_TIMES,
    _ODE_FALLBACK_MAX_STEPS as _ODE_FALLBACK_MAX_STEPS,
    _ODE_FALLBACK_TIME_BUDGET_S as _ODE_FALLBACK_TIME_BUDGET_S,
    _PRESSURE_MODES as _PRESSURE_MODES,
    _PSEUDO_TRANSIENT_MAX_STEPS as _PSEUDO_TRANSIENT_MAX_STEPS,
    _SITE_SUFFIX_RE as _SITE_SUFFIX_RE,
    SteadyStateConditionBatch as SteadyStateConditionBatch,
    SteadyStateSolveStatus as SteadyStateSolveStatus,
    TemperatureLike as TemperatureLike,
    TransientSolution as TransientSolution,
    _build_diffrax_solver as _build_diffrax_solver,
    _diffrax_solver_name as _diffrax_solver_name,
    _finite_array as _finite_array,
    _finite_float_or_none as _finite_float_or_none,
    _reaction_to_equation as _reaction_to_equation,
    _site_token_from_species_name as _site_token_from_species_name,
    _token_counts as _token_counts,
)

if TYPE_CHECKING:
    from hetkin.thermo.models import ThermoModel

logger = logging.getLogger(__name__)


class MicrokineticModel:
    """JAX-native mean-field solver with explicit state passing."""

    _numbers_update_jit_cache: dict[tuple[str, float], Any] | None = None
    _diagnostics_kernel_jit: Any | None = None
    _transient_jit_cache: dict[tuple[int, int | None], Any] | None = None
    # JIT-kernel caches owned by the steady-state / batch solvers are bounded
    # LRU caches (hetkin.core._cache.BoundedIdentityCache) so repeated calls
    # with fresh treedefs/tolerances cannot grow without bound; eviction only
    # forces a recompilation, it never changes results.
    _condition_batch_jit_cache: BoundedIdentityCache[Any] | None = None
    _condition_batch_net_rates_jit_cache: BoundedIdentityCache[Any] | None = None
    _descriptor_obs_jit_cache: dict[int, Any] | None = None
    _transient_dt0_ladder_cache: dict[tuple[Any, ...], Any] | None = None
    _theta_newton_jit_cache: BoundedIdentityCache[Any] | None = None
    _ptc_jit_cache: BoundedIdentityCache[Any] | None = None
    _log_newton_jit_cache: BoundedIdentityCache[Any] | None = None
    _numbers_loop_jit_cache: BoundedIdentityCache[Any] | None = None
    _robust_step_jit_cache: BoundedIdentityCache[Any] | None = None
    _log_ratio_core_jit_cache: BoundedIdentityCache[Any] | None = None
    _log_ratio_batch_jit_cache: BoundedIdentityCache[Any] | None = None

    def __init__(
        self,
        *,
        species: Mapping[str, Species] | None = None,
        reactions: Sequence[Reaction] | None = None,
        network: ReactionNetwork | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: float,
        pressure_bar: float = 1.0,
        gas_composition: Mapping[str, float] | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        thermo_models: dict[str, ThermoModel] | None = None,
        pressure_mode: str = "isobaric",
        gas_inventory: Mapping[str, float] | None = None,
        gas_scale: float | None = None,
        species_formulas: Mapping[str, str] | None = None,
    ) -> None:
        self.temperature = float(temperature)
        self.pressure_bar = float(pressure_bar)
        self.gas_composition = dict(gas_composition or {})
        self.thermo_models: dict[str, ThermoModel] = (
            dict(thermo_models) if thermo_models else {}
        )
        # Isobaric/isochoric pressure mode switch (additive; default behaviour
        # is unchanged).  In "isochoric" mode the gas partial pressures are no
        # longer free parameters: they are derived from a closed gas-element
        # inventory (algebraic closure) at every coverage, see
        # :meth:`gas_partial_pressures_from_inventory`.
        self.pressure_mode = str(pressure_mode).strip().lower()
        if self.pressure_mode not in _PRESSURE_MODES:
            raise ValueError(
                f"pressure_mode must be one of {sorted(_PRESSURE_MODES)} "
                f"(got {pressure_mode!r})"
            )
        self.gas_inventory = dict(gas_inventory or {})
        if gas_scale is not None and float(gas_scale) <= 0.0:
            raise ValueError("gas_scale must be positive")
        self.gas_scale = None if gas_scale is None else float(gas_scale)
        self.species_formulas = dict(species_formulas or {})
        self._gas_composition_matrix: jax.Array | None = None
        self._adsorbate_composition_matrix: jax.Array | None = None
        self._element_order: tuple[str, ...] = ()

        if network is None:
            if species is None or reactions is None:
                raise ValueError("legacy initialization requires species and reactions")
            self.species = dict(species)
            self.reactions = list(reactions)
            network = build_reaction_network(
                tuple(_reaction_to_equation(reaction) for reaction in self.reactions),
                species_order=tuple(self.species.keys()),
            )
            self._explicit_parameters = False
        else:
            self.reactions = list(reactions or ())
            self.species = dict(
                species
                or {
                    name: Species(name=name, role=role)
                    for name, role in zip(
                        network.species_names, network.species_roles, strict=False
                    )
                }
            )
            self._explicit_parameters = parameters is not None

        self.network = network
        self.site_indices = tuple(network.site_indices) or (
            (network.site_index,) if network.site_index >= 0 else ()
        )
        self.site_index = self.site_indices[0] if self.site_indices else -1
        site_index_set = set(self.site_indices)
        self.adsorbate_indices = tuple(
            idx for idx in network.surface_indices if idx not in site_index_set
        )
        self.gas_species = tuple(
            network.species_names[idx] for idx in network.gas_indices
        )
        self.n_adsorbates = len(self.adsorbate_indices)
        (
            self._site_group_tokens,
            self._site_group_site_indices,
            adsorbate_group_ids,
        ) = self._build_site_groups()
        # All site species belonging to each group (token aliases such as
        # ``*`` / ``*_s`` / ``s`` share one group and must all carry the
        # vacant-site coverage).
        self._site_group_member_indices = tuple(
            tuple(
                idx
                for idx in self.site_indices
                if self._site_group_index(idx) == group_id
            )
            for group_id in range(len(self._site_group_tokens))
        )
        self._adsorbate_group_ids = jnp.asarray(adsorbate_group_ids, dtype=jnp.int32)
        # Static (non-traced) group ids for Python-side per-family loops.
        self._adsorbate_group_ids_tuple = tuple(int(g) for g in adsorbate_group_ids)
        stoich_ads = (
            np.asarray(network.stoichiometric_matrix)[list(self.adsorbate_indices), :]
            if self.n_adsorbates
            else np.zeros((0, network.n_reactions), dtype=float)
        )
        # Closed catalytic cycles without an excluded vacancy site conserve
        # sum(theta_ads) == 1.0 identically across all reactions.
        self._closed_site_conservation = bool(
            self.n_adsorbates > 0
            and self.site_index < 0
            and not self._site_group_site_indices
            and stoich_ads.size > 0
            and np.all(np.abs(np.sum(stoich_ads, axis=0)) <= 1.0e-12)
        )
        self.coverage_species = tuple(
            list(self.gas_species)
            + [network.species_names[idx] for idx in self.adsorbate_indices]
            + [network.species_names[idx] for idx in self.site_indices]
        )
        self._electrolyte_indices = tuple(
            idx
            for idx, role in enumerate(network.species_roles)
            if role is SpeciesRole.ELECTROLYTE
        )
        self._bulk_indices = tuple(
            idx
            for idx, role in enumerate(network.species_roles)
            if role is SpeciesRole.BULK
        )

        if parameters is None:
            parameters = self._build_legacy_parameters()
        self.parameters = parameters
        self.gas_partial_pressures = self._default_gas_partial_pressures(
            gas_partial_pressures
        )
        if self.species_formulas:
            self._build_closure_matrices()

    def _build_site_groups(
        self,
    ) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
        if not self.site_indices:
            return (), (), tuple(0 for _ in self.adsorbate_indices)

        token_to_sites: dict[str, list[int]] = {}
        ordered_tokens: list[str] = []
        for site_index in self.site_indices:
            token = _site_token_from_species_name(
                self.network.species_names[site_index]
            )
            key = token or self.network.species_names[site_index]
            if key not in token_to_sites:
                ordered_tokens.append(key)
                token_to_sites[key] = []
            token_to_sites[key].append(site_index)

        token_to_group = {token: idx for idx, token in enumerate(ordered_tokens)}
        default_group = 0
        adsorbate_group_ids: list[int] = []
        for adsorbate_index in self.adsorbate_indices:
            token = _site_token_from_species_name(
                self.network.species_names[adsorbate_index]
            )
            group_id = (
                default_group
                if token is None
                else token_to_group.get(token, default_group)
            )
            adsorbate_group_ids.append(group_id)

        return (
            tuple(ordered_tokens),
            # One representative index per group (first member; every group
            # has at least one member).  All members of a group share the
            # vacant-site coverage (see ``full_coverages``).
            tuple(token_to_sites[token][0] for token in ordered_tokens),
            tuple(adsorbate_group_ids),
        )

    def _site_group_index(self, site_index: int) -> int:
        token = _site_token_from_species_name(self.network.species_names[site_index])
        key = token or self.network.species_names[site_index]
        try:
            return self._site_group_tokens.index(key)
        except ValueError:
            return 0

    def _build_legacy_parameters(self) -> ThermoKineticParameters:
        prefactors = jnp.asarray(
            [max(reaction.pre_exponential, _EPS) for reaction in self.reactions],
            dtype=float,
        )
        reverse_prefactors = jnp.asarray(
            [
                max(
                    (
                        reaction.reverse_pre_exponential
                        if reaction.reverse_pre_exponential is not None
                        else reaction.pre_exponential
                    ),
                    _EPS,
                )
                for reaction in self.reactions
            ],
            dtype=float,
        )
        forward_barriers = jnp.asarray(
            [self.effective_activation_energy(reaction) for reaction in self.reactions],
            dtype=float,
        )
        reverse_barriers = jnp.asarray(
            [
                (
                    self.effective_reverse_activation_energy(reaction)
                    if reaction.reversible
                    else jnp.nan
                )
                for reaction in self.reactions
            ],
            dtype=float,
        )
        return ThermoKineticParameters(
            species_energies=jnp.zeros((self.network.n_species,), dtype=float),
            prefactor_log=jnp.log(prefactors),
            reverse_prefactor_log=jnp.log(reverse_prefactors),
            base_activation_energy=forward_barriers,
            bep_alpha=jnp.zeros((self.network.n_reactions,), dtype=float),
            coverage_interactions=jnp.zeros(
                (self.network.n_reactions, self.network.n_species),
                dtype=float,
            ),
            reverse_activation_energy=reverse_barriers,
        )

    def effective_reverse_activation_energy(self, reaction: Reaction) -> float:
        """Reverse barrier: explicit `reverse_activation_energy` wins, else falls back to forward."""
        if reaction.reverse_activation_energy is None:
            return self.effective_activation_energy(reaction)
        return max(float(reaction.reverse_activation_energy), 0.0)

    def _runtime_parameters(
        self,
        parameters: ThermoKineticParameters | None = None,
    ) -> ThermoKineticParameters:
        if parameters is not None:
            return parameters
        if self._explicit_parameters or not self.reactions:
            return self.parameters
        return self._build_legacy_parameters()

    def _resolve_kinetic_parameters(
        self,
        parameters: ThermoKineticParameters | None,
        temperature: TemperatureLike,
    ) -> ThermoKineticParameters:
        """Resolve parameters once for the current call-site.

        When an explicit ``parameters`` object is supplied, treat it as runtime-ready
        and avoid reapplying dynamic thermo corrections on every RHS evaluation.
        """

        runtime_parameters = self._runtime_parameters(parameters)
        if parameters is not None:
            return runtime_parameters
        return self._effective_parameters(runtime_parameters, temperature)

    def _effective_parameters(
        self,
        parameters: ThermoKineticParameters,
        temperature: float | jax.Array,
    ) -> ThermoKineticParameters:
        """Return parameters with species_energies updated by dynamic thermo models."""
        if not self.thermo_models:
            return parameters
        prev_corr = (
            jnp.asarray(parameters.species_thermo_correction, dtype=float)
            if parameters.species_thermo_correction is not None
            else jnp.zeros_like(parameters.species_energies)
        )
        base_raw = parameters.species_energies - prev_corr
        new_corr = dynamic_species_corrections(
            self.network,
            self.thermo_models,
            temperature,
            like=parameters.species_energies,
        )
        return dataclasses.replace(
            parameters,
            species_energies=base_raw + new_corr,
            species_thermo_correction=new_corr,
        )

    def build_runtime_parameters(
        self,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
    ) -> ThermoKineticParameters:
        resolved_temperature = self.temperature if temperature is None else temperature
        runtime_parameters = self._runtime_parameters(parameters)
        return self._effective_parameters(runtime_parameters, resolved_temperature)

    def _default_gas_partial_pressures(
        self,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None,
    ) -> jax.Array:
        if gas_partial_pressures is None:
            values = [
                self.gas_composition.get(name, 0.0) * self.pressure_bar
                for name in self.gas_species
            ]
            return jnp.asarray(values, dtype=float)
        return self._coerce_gas_partial_pressures(gas_partial_pressures)

    def _coerce_gas_partial_pressures(
        self,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None,
    ) -> jax.Array:
        if gas_partial_pressures is None:
            return self.gas_partial_pressures
        if isinstance(gas_partial_pressures, Mapping):
            return jnp.asarray(
                [
                    float(gas_partial_pressures.get(name, 0.0))
                    for name in self.gas_species
                ],
                dtype=float,
            )
        return jnp.asarray(gas_partial_pressures, dtype=float)

    def _coerce_adsorbate_coverages(
        self,
        coverages: Mapping[str, float] | Sequence[float] | jax.Array | None,
    ) -> jax.Array:
        if coverages is None:
            if self.n_adsorbates == 0:
                return jnp.zeros((0,), dtype=float)
            total_init = 1.0 if self._closed_site_conservation else 0.05
            return jnp.full(
                (self.n_adsorbates,),
                total_init / max(self.n_adsorbates, 1),
                dtype=float,
            )
        if isinstance(coverages, Mapping):
            return jnp.asarray(
                [
                    float(coverages.get(self.network.species_names[idx], 0.0))
                    for idx in self.adsorbate_indices
                ],
                dtype=float,
            )
        return jnp.asarray(coverages, dtype=float)

    def _build_closure_matrices(self) -> None:
        """Build gas/adsorbate element-composition matrices from formulas."""
        if not self.species_formulas:
            return
        all_names = tuple(self.network.species_names)
        missing = [name for name in all_names if name not in self.species_formulas]
        if missing:
            raise ValueError(
                "species_formulas must cover every species; missing: "
                f"{', '.join(missing)}"
            )
        formulas = tuple(self.species_formulas[name] for name in all_names)
        element_order = formula_element_order(formulas)
        composition = formula_element_counts(formulas, elements=element_order)
        gas_indices = (
            tuple(all_names.index(name) for name in self.gas_species)
            if self.gas_species
            else ()
        )
        adsorbate_indices = tuple(
            all_names.index(self.network.species_names[idx])
            for idx in self.adsorbate_indices
        )
        self._element_order = element_order
        if gas_indices:
            self._gas_composition_matrix = composition[
                jnp.asarray(gas_indices, dtype=int), :
            ]
        else:
            self._gas_composition_matrix = jnp.zeros(
                (0, len(element_order)), dtype=float
            )
        if adsorbate_indices:
            self._adsorbate_composition_matrix = composition[
                jnp.asarray(adsorbate_indices, dtype=int), :
            ]
        else:
            self._adsorbate_composition_matrix = jnp.zeros(
                (0, len(element_order)), dtype=float
            )

    @property
    def element_order(self) -> tuple[str, ...]:
        """Element labels of the isochoric closure matrices (if configured)."""
        return self._element_order

    def set_pressure_mode(
        self,
        pressure_mode: str,
        *,
        gas_inventory: Mapping[str, float] | None = None,
        gas_scale: float | None = None,
        species_formulas: Mapping[str, str] | None = None,
    ) -> None:
        """Switch between ``"isobaric"`` and ``"isochoric"`` pressure closure.

        ``isobaric`` (default) keeps gas partial pressures as fixed inputs;
        ``isochoric`` derives them from a closed gas-element inventory via
        :meth:`gas_partial_pressures_from_inventory` at every coverage.
        ``gas_inventory`` maps element -> amount (units consistent with
        ``gas_scale``) and ``gas_scale`` is the amount-to-bar conversion
        factor (partial pressure = remaining amount / ``gas_scale``).
        ``species_formulas`` may (re)set the element composition used by the
        closure (required for ``isochoric`` when not given at construction).
        """
        mode = str(pressure_mode).strip().lower()
        if mode not in _PRESSURE_MODES:
            raise ValueError(
                f"pressure_mode must be one of {sorted(_PRESSURE_MODES)} (got {pressure_mode!r})"
            )
        if species_formulas is not None:
            self.species_formulas = dict(species_formulas)
            self._build_closure_matrices()
        if gas_inventory is not None:
            self.gas_inventory = dict(gas_inventory)
        if gas_scale is not None:
            if float(gas_scale) <= 0.0:
                raise ValueError("gas_scale must be positive")
            self.gas_scale = float(gas_scale)
        self.pressure_mode = mode

    def _inventory_vector(
        self,
        gas_inventory: Mapping[str, float] | jax.Array | None,
    ) -> jax.Array:
        if gas_inventory is None:
            values = self.gas_inventory
        elif isinstance(gas_inventory, Mapping):
            values = dict(gas_inventory)
        else:
            return jnp.asarray(gas_inventory, dtype=float)
        if not self._element_order:
            raise ValueError(
                "isochoric pressure closure requires species_formulas so the "
                "gas/adsorbate element composition is known"
            )
        return jnp.asarray(
            [float(values.get(element, 0.0)) for element in self._element_order],
            dtype=float,
        )

    def gas_partial_pressures_from_inventory(
        self,
        theta_ads: jax.Array,
        *,
        gas_inventory: Mapping[str, float] | jax.Array | None = None,
        gas_scale: float | None = None,
    ) -> jax.Array:
        """Isochoric pressure closure: partial pressures from a gas-element budget.

        The algebraic constraint is that the closed system conserves atoms:
        the gas-phase element amounts are the inventory minus the atoms tied
        up in adsorbates,

            N_rem = N_total - C_ads^T . theta,

        and the partial pressures are the least-squares (or exact, for square
        gas composition) split of the remaining amounts across the gas
        species: ``p = C_gas^+ N_rem / gas_scale``.

        In the infinite-reservoir limit (``gas_scale`` large with the
        inventory scaled to match a fixed pressure) the closure becomes
        coverage-independent and the isochoric solve reduces to the isobaric
        one, which is the documented limit-consistency property.
        """
        theta_projected = self._project_adsorbates(theta_ads)
        if self._gas_composition_matrix is None:
            raise ValueError(
                "isochoric pressure closure requires species_formulas (element "
                "composition of gas and adsorbate species)"
            )
        scale = self.gas_scale if gas_scale is None else gas_scale
        if scale is None:
            raise ValueError(
                "isochoric pressure closure requires gas_scale (amount-to-bar factor)"
            )
        inventory = self._inventory_vector(gas_inventory)
        assert self._adsorbate_composition_matrix is not None  # set by _set_composition
        surface_amounts = self._adsorbate_composition_matrix.T @ theta_projected
        remaining = jnp.maximum(inventory - surface_amounts, 0.0)
        pressures = element_amounts_to_species_amounts(
            self._gas_composition_matrix, remaining
        ) / float(scale)
        return jnp.maximum(pressures, 0.0)

    def _project_adsorbates(self, theta_ads: jax.Array) -> jax.Array:
        if self.n_adsorbates == 0:
            return jnp.zeros((0,), dtype=float)
        clipped = jnp.clip(theta_ads, 0.0, 1.0)
        tiny = float(jnp.finfo(clipped.dtype).tiny)
        if not self._site_group_site_indices:
            total = jnp.sum(clipped)
            if self._closed_site_conservation:
                uniform = jnp.full_like(clipped, 1.0 / max(self.n_adsorbates, 1))
                safe_closed = jnp.where(total > tiny, total, 1.0)
                return jnp.where(total > tiny, clipped / safe_closed, uniform)
            safe_total = jnp.where(total > 1.0 - tiny, total, 1.0)
            scale = jnp.minimum(1.0, (1.0 - tiny) / safe_total)
            return jnp.where(total > 1.0 - tiny, clipped * scale, clipped)

        projected = clipped
        for group_id in range(len(self._site_group_site_indices)):
            mask = self._adsorbate_group_ids == group_id
            group_total = jnp.sum(jnp.where(mask, projected, 0.0))
            safe_group = jnp.where(group_total > 1.0 - tiny, group_total, 1.0)
            scale = jnp.minimum(1.0, (1.0 - tiny) / safe_group)
            scaled = jnp.where(mask, projected * scale, projected)
            projected = jnp.where(mask & (group_total > 1.0 - tiny), scaled, projected)
        return projected

    def full_coverages(
        self,
        theta_ads: jax.Array,
        *,
        theta_vacant: jax.Array | None = None,
    ) -> jax.Array:
        """Return a full species-aligned surface coverage vector.

        ``theta_vacant`` (optional, keyword-only) carries the vacant-site
        coverage of each site family directly — aligned per adsorbate (the
        vacancy of each adsorbate's family), a length-1 vector, or a scalar.
        When supplied, the vacancy entries are taken from it and the
        ``1 - sum(theta)`` reconstruction is skipped entirely: the log-ratio
        steady-state solver passes the analytic vacancy here so trace
        vacancies (``theta_* ~ 1e-12``) keep full float64 relative precision
        instead of being quantised to multiples of ``ulp(1)``.

        Without ``theta_vacant`` the vacancy is ``phi_delta(1 - sum(theta))``
        with the smooth positive part ``phi_delta(v) = (v + sqrt(v^2 + 4d^2))/2``
        (``delta = 1e-20``) instead of the old hard ``max(v, tiny)``: the
        function is ``C^oo`` (its derivative never vanishes, so AD sees no
        kink at saturation), never underflows, and for any vacancy
        ``v >= 1e-12`` the relative deviation ``(delta/v)**2 <= 1e-16`` is
        below machine epsilon — every previously published number is
        unchanged.
        """

        theta_ads = self._project_adsorbates(theta_ads)
        full = jnp.zeros((self.network.n_species,), dtype=float)
        if self.n_adsorbates:
            full = full.at[jnp.asarray(self.adsorbate_indices)].set(theta_ads)
        vacant_input: jax.Array | None = None
        if theta_vacant is not None:
            vacant_input = jnp.asarray(theta_vacant, dtype=float)
        if self._site_group_site_indices:
            for group_id, site_index in enumerate(self._site_group_site_indices):
                if vacant_input is not None:
                    group_adsorbates = [
                        idx
                        for idx, g in enumerate(self._adsorbate_group_ids_tuple)
                        if g == group_id
                    ]
                    if group_adsorbates:
                        vacant = (
                            vacant_input[group_adsorbates[0]]
                            if vacant_input.ndim > 0
                            else vacant_input
                        )
                    else:
                        vacant = smooth_positive_part(1.0)
                else:
                    group_total = jnp.sum(
                        jnp.where(self._adsorbate_group_ids == group_id, theta_ads, 0.0)
                    )
                    vacant = smooth_positive_part(1.0 - group_total)
                full = full.at[site_index].set(vacant)
                for member_index in self._site_group_member_indices[group_id]:
                    full = full.at[member_index].set(vacant)
        elif self.site_index >= 0:
            if vacant_input is not None:
                if vacant_input.ndim > 0 and vacant_input.shape[0] > 0:
                    vacant = vacant_input[0]
                elif vacant_input.ndim == 0:
                    vacant = vacant_input
                else:
                    vacant = smooth_positive_part(1.0 - jnp.sum(theta_ads))
            else:
                vacant = smooth_positive_part(1.0 - jnp.sum(theta_ads))
            full = full.at[self.site_index].set(vacant)
        return full

    def activity_vector(
        self,
        theta_ads: jax.Array,
        *,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        theta_vacant: jax.Array | None = None,
    ) -> jax.Array:
        """Return species activities aligned to the network ordering.

        ``theta_vacant`` (optional, keyword-only) is forwarded to
        :meth:`full_coverages`; see there for the exact-vacancy contract.
        """

        activities = self.full_coverages(theta_ads, theta_vacant=theta_vacant)
        tiny = float(jnp.finfo(activities.dtype).tiny)
        gas_pressures = self._coerce_gas_partial_pressures(gas_partial_pressures)
        if len(self.gas_species):
            activities = activities.at[jnp.asarray(self.network.gas_indices)].set(
                jnp.maximum(gas_pressures, tiny)
            )
        if self._electrolyte_indices:
            activities = activities.at[jnp.asarray(self._electrolyte_indices)].set(1.0)
        if self._bulk_indices:
            activities = activities.at[jnp.asarray(self._bulk_indices)].set(1.0)
        return jnp.maximum(activities, tiny)

    def forward_rate_constants_array(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
    ) -> jax.Array:
        T = self.temperature if temperature is None else temperature
        params = self._resolve_kinetic_parameters(parameters, T)
        return arrhenius_rate_constants(
            self.network,
            params,
            temperature=T,
            coverages=self.full_coverages(theta_ads),
        )

    def reverse_rate_constants_array(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
    ) -> jax.Array:
        T = self.temperature if temperature is None else temperature
        params = self._resolve_kinetic_parameters(parameters, T)
        return reverse_arrhenius_rate_constants(
            self.network,
            params,
            temperature=T,
            coverages=self.full_coverages(theta_ads),
        )

    def _kinetic_terms(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        theta_vacant: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Evaluate ``(k_fwd, k_rev, reactant_activity, product_activity)`` once.

        Shared evaluation core of :meth:`net_rates_array` and
        :meth:`_gross_flux_scale_array` so the solvers can compute the
        residual and its flux scale from a single rate evaluation.  The
        ``theta_vacant`` exact-vacancy contract of :meth:`full_coverages`
        applies to every rate constant and activity term.
        """

        T = self.temperature if temperature is None else temperature
        params = self._resolve_kinetic_parameters(parameters, T)
        coverages = self.full_coverages(theta_ads, theta_vacant=theta_vacant)
        activities = self.activity_vector(
            theta_ads,
            gas_partial_pressures=gas_partial_pressures,
            theta_vacant=theta_vacant,
        )
        log_activities = jnp.log(activities)
        reactant_activity = jnp.exp(self.network.reactant_matrix.T @ log_activities)
        product_activity = jnp.exp(self.network.product_matrix.T @ log_activities)
        forward = arrhenius_rate_constants(
            self.network,
            params,
            temperature=T,
            coverages=coverages,
        )
        reverse = reverse_arrhenius_rate_constants(
            self.network,
            params,
            temperature=T,
            coverages=coverages,
        )
        return forward, reverse, reactant_activity, product_activity

    def net_rates_array(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        theta_vacant: jax.Array | None = None,
    ) -> jax.Array:
        """Net reaction rates ``k_f * a_reactants - k_r * a_products``.

        ``theta_vacant`` (optional, keyword-only) carries the exact vacant-site
        coverage through to every rate term; see :meth:`full_coverages`.  The
        log-ratio steady-state solver always passes the analytic vacancy so
        the residual keeps full float64 precision at trace vacancies.
        """

        forward, reverse, reactant_activity, product_activity = self._kinetic_terms(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            theta_vacant=theta_vacant,
        )
        return forward * reactant_activity - reverse * product_activity

    def _flux_scale_array(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> jax.Array:
        """Largest forward+reverse reaction-flux magnitude (traced-safe).

        Traced counterpart of the eager Newton paths' float() flux-scale
        convergence fallback: the largest per-reaction ``fwd * reactant
        activity + rev * product activity`` magnitude, which stays ~1e8+
        near equilibrium even though the *net* rates cancel to ~0, so it is
        the honest scale for relative residual convergence.
        """

        T = self.temperature if temperature is None else temperature
        params = self._resolve_kinetic_parameters(parameters, T)
        activities = self.activity_vector(
            theta_ads, gas_partial_pressures=gas_partial_pressures
        )
        log_activities = jnp.log(activities)
        reactant_activity = jnp.exp(self.network.reactant_matrix.T @ log_activities)
        product_activity = jnp.exp(self.network.product_matrix.T @ log_activities)
        forward = arrhenius_rate_constants(
            self.network,
            params,
            temperature=T,
            coverages=self.full_coverages(theta_ads),
        )
        reverse = reverse_arrhenius_rate_constants(
            self.network,
            params,
            temperature=T,
            coverages=self.full_coverages(theta_ads),
        )
        return jnp.max(forward * reactant_activity + reverse * product_activity)

    def _gross_flux_scale_array(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        theta_vacant: jax.Array | None = None,
    ) -> jax.Array:
        """Per-equation gross flux scale ``S_i`` for the scaled-residual test.

        For every surface equation ``i`` (each adsorbate row of the surface
        balance; the vacant-site row of every site group is a linear
        combination of the adsorbate rows through site conservation, so it
        adds no independent equation),

            ``S_i = sum_j |nu_ij| (r_fwd_j + r_rev_j)``

        with ``nu_ij`` the stoichiometric coefficient of species ``i`` in
        reaction ``j``.  Because ``|F_i| = |sum_j nu_ij (r_fwd_j -
        r_rev_j)| <= S_i`` at every state, ``|F_i| / S_i`` is the relative
        net-rate imbalance of equation ``i`` — exactly the scale the
        float64 rounding floor of ``F_i`` is proportional to.  A species
        whose every rate term is tiny therefore gets its own tiny
        denominator instead of being judged against a global tolerance
        (the traced-safe counterpart of the scalar
        :meth:`_flux_scale_array` tier).  ``theta_vacant`` (optional) is the
        exact-vacancy contract of :meth:`full_coverages`; the log-ratio
        solver passes the analytic vacancy so ``S_i`` and ``F_i`` share one
        rate evaluation with no ``1 - sum(theta)`` cancellation.  Traced-safe:
        only ``parameters`` / ``temperature`` / ``gas_partial_pressures`` /
        ``theta_vacant`` may be tracers.
        """

        forward, reverse, reactant_activity, product_activity = self._kinetic_terms(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            theta_vacant=theta_vacant,
        )
        gross = forward * reactant_activity + reverse * product_activity
        stoich_ads = jnp.abs(
            jnp.asarray(self.network.stoichiometric_matrix)[
                jnp.asarray(self.adsorbate_indices), :
            ]
        )
        return stoich_ads @ gross

    def _eager_flux_scale(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> float:
        """Eager float() flux scale for the relative convergence tier.

        Eager counterpart of :meth:`_flux_scale_array`; returns 1.0 when the
        evaluation fails so the relative tier degrades to the absolute
        tolerance instead of masking the solve.
        """

        try:
            return float(
                self._flux_scale_array(
                    theta_ads,
                    parameters=parameters,
                    temperature=temperature,
                    gas_partial_pressures=gas_partial_pressures,
                )
            )
        except (RuntimeError, ValueError, TypeError, ArithmeticError):
            logger.debug("relative flux-scale convergence check failed", exc_info=True)
            return 1.0

    def surface_source_terms(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        theta_vacant: jax.Array | None = None,
    ) -> jax.Array:
        """Surface balance ``F = stoich_ads @ net_rates``.

        ``theta_vacant`` (optional, keyword-only) carries the exact
        vacant-site coverage of every site family into the rate evaluation;
        when it is supplied the ``1 - sum(theta)`` reconstruction inside
        :meth:`full_coverages` is skipped, so trace vacancies keep full
        float64 relative precision (see :meth:`full_coverages`).
        """

        theta_ads = self._project_adsorbates(theta_ads)
        if self.n_adsorbates == 0:
            return jnp.zeros((0,), dtype=float)
        return self.network.stoichiometric_matrix[
            jnp.asarray(self.adsorbate_indices),
            :,
        ] @ self.net_rates_array(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            theta_vacant=theta_vacant,
        )

    def gas_source_terms(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> jax.Array:
        if not self.network.gas_indices:
            return jnp.zeros((0,), dtype=float)
        return self.network.stoichiometric_matrix[
            jnp.asarray(self.network.gas_indices),
            :,
        ] @ self.net_rates_array(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )

    def _solve_isochoric_steady_state(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        solver_method: str = "newton",
        max_outer_iterations: int = 48,
        pressure_tolerance: float = 1e-08,
    ) -> tuple[jax.Array, int, bool, float, str]:
        return _steady_solvers._solve_isochoric_steady_state(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            max_outer_iterations=max_outer_iterations,
            pressure_tolerance=pressure_tolerance,
        )

    def boltzmann_initial_guesses(
        self,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        n_guesses: int = 8,
    ) -> jax.Array:
        return _steady_solvers.boltzmann_initial_guesses(
            self,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            n_guesses=n_guesses,
        )

    def solve_steady_state_coverages_multi_guess(
        self,
        *,
        n_guesses: int = 8,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        refine: bool = True,
    ) -> tuple[jax.Array, SteadyStateSolveStatus]:
        return _steady_solvers.solve_steady_state_coverages_multi_guess(
            self,
            n_guesses=n_guesses,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            refine=refine,
        )

    def _solve_steady_state_ptc(
        self,
        *,
        initial_guess: jax.Array,
        parameters: ThermoKineticParameters,
        temperature: jax.Array,
        gas_partial_pressures: jax.Array,
        max_iterations: int = 120,
        tolerance: float = 1e-10,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _steady_solvers._solve_steady_state_ptc(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )

    def _run_jitted_ptc(
        self,
        initial_guess: jax.Array,
        *,
        parameters: ThermoKineticParameters,
        temperature: TemperatureLike,
        gas_partial_pressures: jax.Array,
        max_iterations: int = 120,
        tolerance: float = 1e-10,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _steady_solvers._run_jitted_ptc(
            self,
            initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )

    def _newton_update(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        tolerance: float = 1.0e-10,
    ) -> tuple[jax.Array, jax.Array]:
        return _steady_solvers._newton_update(
            self,
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )

    def _pseudo_transient_seed(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        final_time: float = 0.001,
    ) -> jax.Array:
        return _steady_solvers._pseudo_transient_seed(
            self,
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            final_time=final_time,
        )

    def solve_steady_state_coverages(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        solver_method: str = "auto",
        pressure_mode: str | None = None,
        step_tolerance: float | None = 1e-8,
    ) -> jax.Array:
        return _steady_solvers.solve_steady_state_coverages(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode=pressure_mode,
            step_tolerance=step_tolerance,
        )

    def solve_steady_state_coverages_with_status(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        solver_method: str = "auto",
        pressure_mode: str | None = None,
        step_tolerance: float | None = 1e-8,
    ) -> tuple[jax.Array, SteadyStateSolveStatus]:
        return _steady_solvers.solve_steady_state_coverages_with_status(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode=pressure_mode,
            step_tolerance=step_tolerance,
        )

    def _solve_robust_steady_state(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 100,
        tolerance: float = 1e-10,
    ) -> tuple[jax.Array, int, bool, float, str]:
        return _steady_solvers._solve_robust_steady_state(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )

    def _solve_steady_state_coverages_with_iterations(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        solver_method: str = "auto",
        pressure_mode: str | None = None,
        step_tolerance: float | None = 1e-8,
    ) -> tuple[jax.Array, int | jax.Array, bool | jax.Array, float | jax.Array, str]:
        return _steady_solvers._solve_steady_state_coverages_with_iterations(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode=pressure_mode,
            step_tolerance=step_tolerance,
        )

    def _x_to_theta(self, x: jax.Array) -> jax.Array:
        return _steady_solvers._x_to_theta(self, x)

    def _theta_to_x(self, theta: jax.Array) -> jax.Array:
        return _steady_solvers._theta_to_x(self, theta)

    def _solve_log_space_steady_state(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 200,
        tolerance: float = 1e-10,
    ) -> tuple[jax.Array, int, bool, float, str]:
        return _steady_solvers._solve_log_space_steady_state(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )

    def _numbers_theta_to_x(self, theta_ads: jax.Array, *, mode: str) -> jax.Array:
        return _steady_solvers._numbers_theta_to_x(self, theta_ads, mode=mode)

    def _numbers_x_to_theta(self, x: jax.Array, *, mode: str) -> jax.Array:
        return _steady_solvers._numbers_x_to_theta(self, x, mode=mode)

    def _numbers_dtheta_dx(self, x: jax.Array, *, mode: str) -> jax.Array:
        return _steady_solvers._numbers_dtheta_dx(self, x, mode=mode)

    def _numbers_pseudo_inverse(
        self, matrix: jax.Array, *, rcond: float = _NUMBERS_DEFAULT_RCOND
    ) -> jax.Array:
        return _steady_solvers._numbers_pseudo_inverse(self, matrix, rcond=rcond)

    def _numbers_newton_update(
        self,
        x: jax.Array,
        *,
        mode: str,
        parameters: ThermoKineticParameters | None,
        temperature: TemperatureLike | None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None,
        rcond: float = _NUMBERS_DEFAULT_RCOND,
        tolerance: float = 1.0e-10,
    ) -> tuple[jax.Array, jax.Array]:
        return _steady_solvers._numbers_newton_update(
            self,
            x,
            mode=mode,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            rcond=rcond,
            tolerance=tolerance,
        )

    def _solve_numbers_steady_state(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        mode: str = "squared",
        rcond: float = _NUMBERS_DEFAULT_RCOND,
    ) -> tuple[jax.Array, int | jax.Array, bool | jax.Array, float | jax.Array, str]:
        return _steady_solvers._solve_numbers_steady_state(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            mode=mode,
            rcond=rcond,
        )

    def solve_steady_state_condition_batch(
        self,
        *,
        temperatures: Sequence[TemperatureLike] | jax.Array,
        gas_partial_pressures: Sequence[Mapping[str, float] | jax.Array] | jax.Array,
        parameters: (
            ThermoKineticParameters | Sequence[ThermoKineticParameters] | None
        ) = None,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        n_guesses: int = 8,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        solver_method: str = "multi_guess",
        return_net_rates: bool = False,
        fallback_on_high_residual: bool = True,
    ) -> SteadyStateConditionBatch:
        return _batch_solvers.solve_steady_state_condition_batch(
            self,
            temperatures=temperatures,
            gas_partial_pressures=gas_partial_pressures,
            parameters=parameters,
            initial_guess=initial_guess,
            n_guesses=n_guesses,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            return_net_rates=return_net_rates,
            fallback_on_high_residual=fallback_on_high_residual,
        )

    def solve_steady_state_batch_log_ratio(
        self,
        *,
        temperatures: Sequence[TemperatureLike] | jax.Array,
        gas_partial_pressures: Sequence[Mapping[str, float] | jax.Array] | jax.Array,
        parameters: (
            ThermoKineticParameters | Sequence[ThermoKineticParameters] | None
        ) = None,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        tolerance: float = 1e-10,
        max_iterations: int = 64,
        return_net_rates: bool = False,
    ) -> _batch_solvers.LogRatioBatchResult:
        """Batched log-ratio steady-state solve: one ``jax.vmap``, no host fallback.

        See :func:`hetkin.meanfield._batch_solvers.solve_steady_state_batch_log_ratio`
        for the parameter/stacking contract and the returned fields.  This is
        the deterministic post-review batch engine (``jit``/``vmap``/GPU
        clean): batch results are bitwise identical to serial per-row solves.
        """
        return _batch_solvers.solve_steady_state_batch_log_ratio(
            self,
            temperatures=temperatures,
            gas_partial_pressures=gas_partial_pressures,
            parameters=parameters,
            initial_guess=initial_guess,
            tolerance=tolerance,
            max_iterations=max_iterations,
            return_net_rates=return_net_rates,
        )

    def _ode_steady_state_fallback(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        tolerance: float = 1e-10,
    ) -> tuple[jax.Array, float]:
        return _batch_solvers._ode_steady_state_fallback(
            self,
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )

    def scan_steady_states(
        self,
        *,
        temperatures: jax.Array,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> jax.Array:
        return _batch_solvers.scan_steady_states(
            self, temperatures=temperatures, initial_guess=initial_guess
        )

    def stability_diagnostics(
        self,
        theta_ads: jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> dict[str, float | int | bool]:
        return _transient_solvers.stability_diagnostics(
            self,
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )

    def integrate_transient(
        self,
        *,
        final_time: float,
        num_points: int,
        initial_coverages: (
            Mapping[str, float] | Sequence[float] | jax.Array | None
        ) = None,
        parameters: ThermoKineticParameters | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        temperature: TemperatureLike | None = None,
        max_steps: int | None = None,
        throw: bool = True,
    ) -> TransientSolution:
        return _transient_solvers.integrate_transient(
            self,
            final_time=final_time,
            num_points=num_points,
            initial_coverages=initial_coverages,
            parameters=parameters,
            gas_partial_pressures=gas_partial_pressures,
            temperature=temperature,
            max_steps=max_steps,
            throw=throw,
        )

    def initial_coverages(self) -> dict[str, float]:
        return _transient_solvers.initial_coverages(self)

    def solve_steady_state(
        self,
        *,
        initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        max_iterations: int = 64,
        tolerance: float = 1e-10,
        solver_method: str = "auto",
        pressure_mode: str | None = None,
    ) -> SteadyStateResult:
        return _transient_solvers.solve_steady_state(
            self,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode=pressure_mode,
        )

    def effective_activation_energy(self, reaction: Reaction) -> float:
        return _transient_solvers.effective_activation_energy(self, reaction)

    def forward_rate_constants(
        self, coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None
    ) -> dict[str, float]:
        return _transient_solvers.forward_rate_constants(self, coverages)

    def net_reaction_rates(
        self, coverages: Mapping[str, float] | Sequence[float] | jax.Array
    ) -> dict[str, float]:
        return _transient_solvers.net_reaction_rates(self, coverages)

    def turnover_frequencies(
        self,
        coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        *,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> dict[str, float]:
        return _transient_solvers.turnover_frequencies(
            self,
            coverages,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )

    def product_selectivity(
        self,
        coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        *,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> dict[str, float]:
        return _transient_solvers.product_selectivity(
            self,
            coverages,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )

    def directional_rates(
        self,
        coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    ) -> dict[str, tuple[float, float]]:
        return _transient_solvers.directional_rates(
            self,
            coverages,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )

    def rate_constant_diagnostics(
        self,
        coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
    ) -> dict[str, object]:
        return _transient_solvers.rate_constant_diagnostics(
            self, coverages, parameters=parameters, temperature=temperature
        )
