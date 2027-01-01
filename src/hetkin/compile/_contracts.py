#!/usr/bin/env python3
"""Compiled problem dataclasses, reactor contracts, and runtime projections."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
import math

import jax
import jax.numpy as jnp

from hetkin.core import (
    ElementaryStep,
    Reaction,
    ReactionNetwork,
    Species,
    ThermoKineticParameters,
)
from hetkin.core._cache import BoundedIdentityCache, identity_token
from hetkin.core.units import GAS_CONSTANT_J
from hetkin.electrochem import ElectrochemicalMicrokineticModel
from hetkin.lattice import (
    AcceleratedKMC,
    ClusterExpansion,
    EventDrivenKMC,
    Lattice,
    MultiSiteLattice,
    NanoparticleGeometry,
    RateRescalingConfig,
)
from hetkin.meanfield import MicrokineticModel
from hetkin.schema import (
    ConditionSet,
    DoubleLayerCorrection,
    ElectrochemAdjustment,
    LatticeNumerics,
    MeanfieldNumerics,
    ParameterSet,
    ProblemDefinition,
)
from hetkin.schema.validation import SchemaValidationError
from hetkin.thermo import ThermoModel

from ._kinetics import (
    _as_float,
    _as_int,
    _electrochem_by_reaction,
    _float_or_none,
    _require_concrete_conditions,
    _validate_compiled_kinetic_parameters,
    _validate_explicit_detailed_balance,
)

# Detailed-balance validation is deterministic in (compiled problem, resolved
# condition overrides).  Caching the validated condition tuples keeps the
# compile -> prepare workflow from emitting the same UserWarning once per
# ``build_runtime_parameters()`` call; a different condition set revalidates.
_DETAILED_BALANCE_VALIDATED: BoundedIdentityCache[bool] = BoundedIdentityCache(maxsize=256)


@dataclass(frozen=True, slots=True)
class CompiledMeanfieldState:
    """Compiled mean-field initialization payload for solver calls."""

    surface_coverages: dict[str, float]
    gas_partial_pressures_bar: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class MeanfieldReactorContract:
    """Executable reactor-side contract preserved from imported metadata."""

    reactor_type: str
    reactor_mode: str
    volume_m3: float | None = None
    catalyst_area_per_volume_m_inv: float | None = None
    initial_gas_mole_fractions: dict[str, float] | None = None
    initial_gas_moles: dict[str, float] | None = None
    site_loading_mol: float | None = None
    total_site_loading_mol: float | None = None
    site_loading_by_site_mol: dict[str, float] | None = None
    residence_time_s: float | None = None
    space_time_s: float | None = None
    length_m: float | None = None
    feed_molar_flows: dict[str, float] | None = None
    inlet_molar_flows: dict[str, float] | None = None
    tpd_T_start_k: float | None = None
    tpd_T_end_k: float | None = None
    tpd_ramp_rate_k_per_s: float | None = None
    reaction_enthalpies_ev: dict[str, float] | None = None
    heat_capacity_j_per_mol_k: float | None = None
    molar_density_mol_per_m3: float | None = None
    heat_transfer_coefficient_w_m2_k: float | None = None
    wall_temperature_k: float | None = None
    transport: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class MeanfieldRuntimeContract:
    """Execution-facing contract bundle preserved across compile and prepare layers."""

    descriptor: dict[str, object] | None = None
    reactor: MeanfieldReactorContract | None = None
    adsorption_by_reaction: dict[str, dict[str, object]] = field(default_factory=dict)
    electrochem_by_reaction: dict[str, dict[str, object]] = field(default_factory=dict)
    double_layer_by_species: dict[str, dict[str, object]] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, object]:
        return {
            "descriptor": None if self.descriptor is None else deepcopy(self.descriptor),
            "reactor": None if self.reactor is None else _reactor_contract_metadata(self.reactor),
            "adsorption_by_reaction": deepcopy(self.adsorption_by_reaction),
            "electrochem_by_reaction": deepcopy(self.electrochem_by_reaction),
            "double_layer_by_species": deepcopy(self.double_layer_by_species),
        }


@dataclass(frozen=True, slots=True)
class MeanfieldRuntimeOptions:
    """Compiled mean-field numerics exposed as explicit solver options."""

    max_iterations: int
    tolerance: float
    transient_end_time_s: float | None
    transient_time_points: int
    solver_method: str = "auto"

    def steady_state_kwargs(self) -> dict[str, int | float | str]:
        return {
            "max_iterations": self.max_iterations,
            "tolerance": self.tolerance,
            "solver_method": self.solver_method,
        }

    def transient_kwargs(self) -> dict[str, int | float]:
        if self.transient_end_time_s is None:
            raise SchemaValidationError(
                "meanfield transient runtime options require transient_end_time_s to be configured"
            )
        return {
            "final_time": self.transient_end_time_s,
            "num_points": self.transient_time_points,
        }


@dataclass(frozen=True, slots=True)
class CompiledLatticeState:
    """Compiled lattice occupancy seed, separate from the runtime model object."""

    site_codes: jax.Array | None


@dataclass(frozen=True, slots=True)
class LatticeRuntimeOptions:
    """Compiled lattice numerics exposed as explicit execution controls."""

    max_events: int
    random_seed: int
    sampling_interval: int
    warmup_events: int

    def run_kwargs(self) -> dict[str, int]:
        return {"steps": self.max_events}

    def sample_steps(self) -> jax.Array:
        return jnp.arange(
            self.warmup_events,
            self.max_events + 1,
            self.sampling_interval,
            dtype=jnp.int32,
        )

    def trajectory_kwargs(self) -> dict[str, jax.Array]:
        return {"sample_steps": self.sample_steps()}


@dataclass(frozen=True, slots=True)
class CompiledMeanfieldProblem:
    """Compiled mean-field problem with runtime inputs kept explicit."""

    definition: ProblemDefinition
    species: dict[str, Species]
    reactions: tuple[Reaction, ...]
    network: ReactionNetwork
    parameters: ThermoKineticParameters
    numerics: MeanfieldNumerics | None
    gas_partial_pressures_bar: jax.Array
    initial_surface_coverages: dict[str, float]
    initial_gas_partial_pressures_bar: dict[str, float]
    uses_electrochem: bool
    reactor_contract: MeanfieldReactorContract | None = None
    thermo_models: dict[str, ThermoModel] = field(default_factory=dict)
    double_layer_by_species: dict[str, DoubleLayerCorrection] = field(default_factory=dict)
    missing_kinetics_reactions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.thermo_models is None:
            object.__setattr__(self, "thermo_models", {})
        if self.double_layer_by_species is None:
            object.__setattr__(self, "double_layer_by_species", {})

    def build_initial_state(self) -> CompiledMeanfieldState:
        return CompiledMeanfieldState(
            surface_coverages=dict(self.initial_surface_coverages),
            gas_partial_pressures_bar=dict(self.initial_gas_partial_pressures_bar),
        )

    def build_runtime_options(self) -> MeanfieldRuntimeOptions:
        numerics = self.numerics if self.numerics is not None else MeanfieldNumerics()
        return MeanfieldRuntimeOptions(
            max_iterations=numerics.max_newton_iterations,
            tolerance=numerics.steady_state_tolerance,
            transient_end_time_s=numerics.transient_end_time_s,
            transient_time_points=numerics.transient_time_points,
            solver_method=numerics.solver_method,
        )

    def build_model(self) -> MicrokineticModel | ElectrochemicalMicrokineticModel:
        return self._build_model()

    def build_runtime_contract(self) -> MeanfieldRuntimeContract:
        return MeanfieldRuntimeContract(
            descriptor=_compile_descriptor_runtime_contract(self.definition),
            reactor=self.reactor_contract,
            adsorption_by_reaction=_compile_adsorption_runtime_contract(self.definition.thermo),
            electrochem_by_reaction=_compile_electrochem_runtime_contract(self.definition.thermo),
            double_layer_by_species=_compile_double_layer_runtime_contract(self.definition.thermo),
        )

    def build_runtime_parameters(
        self,
        *,
        temperature_k: float | None = None,
        potential_v: float | None = None,
        ph: float | None = None,
    ) -> ThermoKineticParameters:
        """Materialize runtime-consistent parameters for the current execution conditions.

        This closes the gap between compile-time packed arrays and execution-time
        parameter state:

        - electrochemical forward/reverse barriers are rebuilt against the active potential
        - explicit reverse prefactors are preserved
        - dynamic thermo models are applied at the active temperature
        """

        model = self._build_model(
            temperature_k=temperature_k,
            potential_v=potential_v,
            ph=ph,
        )
        parameters = model.build_runtime_parameters(temperature=model.temperature)
        parameters = _apply_catmap_simple_electrochemical_runtime_projection(
            self.definition,
            self.network,
            parameters,
            potential_v=(
                model.potential if isinstance(model, ElectrochemicalMicrokineticModel) else 0.0
            ),
        )
        _validate_compiled_kinetic_parameters(
            parameters,
            network=self.network,
            temperature_k=float(model.temperature),
        )
        validation_key = (
            identity_token(self),
            None if temperature_k is None else float(temperature_k),
            None if potential_v is None else float(potential_v),
            None if ph is None else float(ph),
        )
        if _DETAILED_BALANCE_VALIDATED.get(validation_key) is None:
            _validate_explicit_detailed_balance(
                self.definition,
                network=self.network,
                parameters=parameters,
                temperature_k=float(model.temperature),
            )
            _DETAILED_BALANCE_VALIDATED.set(validation_key, True, tracked_objects=(self,))
        return parameters

    def _build_model(
        self,
        *,
        temperature_k: float | None = None,
        potential_v: float | None = None,
        ph: float | None = None,
    ) -> MicrokineticModel | ElectrochemicalMicrokineticModel:
        conditions = _require_concrete_conditions(self.definition)
        projected_conditions = _apply_descriptor_condition_projection(
            self.definition,
            conditions=conditions,
        )
        resolved_temperature = _as_float(
            projected_conditions.temperature_k if temperature_k is None else temperature_k
        )
        resolved_potential = _as_float(
            (projected_conditions.potential_v or 0.0) if potential_v is None else potential_v
        )
        resolved_ph = _as_float((projected_conditions.ph or 0.0) if ph is None else ph)
        if self.uses_electrochem:
            return ElectrochemicalMicrokineticModel(
                species=self.species,
                reactions=self.reactions,
                network=self.network,
                parameters=self.parameters,
                temperature=resolved_temperature,
                pressure_bar=projected_conditions.total_pressure_bar,
                gas_composition=dict(projected_conditions.gas_mole_fractions),
                gas_partial_pressures=self.gas_partial_pressures_bar,
                thermo_models=self.thermo_models or None,
                double_layer_by_species=self.double_layer_by_species or None,
                potential=resolved_potential,
                pH=resolved_ph,
            )
        return MicrokineticModel(
            species=self.species,
            reactions=self.reactions,
            network=self.network,
            parameters=self.parameters,
            temperature=resolved_temperature,
            pressure_bar=projected_conditions.total_pressure_bar,
            gas_composition=dict(projected_conditions.gas_mole_fractions),
            gas_partial_pressures=self.gas_partial_pressures_bar,
            thermo_models=self.thermo_models or None,
        )


@dataclass(frozen=True, slots=True)
class CompiledLatticeProblem:
    """Compiled lattice KMC problem with explicit runtime state and numerics APIs."""

    definition: ProblemDefinition
    numerics: LatticeNumerics
    lattice_shape: tuple[int, ...]
    lattice_model: Lattice | MultiSiteLattice | NanoparticleGeometry
    initial_site_codes: jax.Array | None
    steps: tuple[ElementaryStep, ...]
    cluster_expansion: ClusterExpansion
    missing_kinetics_reactions: tuple[str, ...] = ()

    def build_initial_state(self) -> CompiledLatticeState:
        site_codes = None
        if self.initial_site_codes is not None:
            site_codes = jnp.asarray(self.initial_site_codes, dtype=jnp.int32)
        return CompiledLatticeState(site_codes=site_codes)

    def build_runtime_options(self) -> LatticeRuntimeOptions:
        return LatticeRuntimeOptions(
            max_events=self.numerics.max_events,
            random_seed=self.numerics.random_seed,
            sampling_interval=self.numerics.sampling_interval,
            warmup_events=self.numerics.warmup_events,
        )

    def build_model(
        self, *, runtime_options: LatticeRuntimeOptions | None = None
    ) -> EventDrivenKMC:
        conditions = _require_concrete_conditions(self.definition)
        options = self.build_runtime_options() if runtime_options is None else runtime_options
        acceleration = self.definition.solver.acceleration
        if acceleration is None:
            return EventDrivenKMC(
                lattice=self.lattice_model,
                mechanism=self.steps,
                cluster_expansion=self.cluster_expansion,
                temperature=conditions.temperature_k,
                pressure_bar=conditions.total_pressure_bar,
                gas_composition=dict(conditions.gas_mole_fractions),
                random_seed=options.random_seed,
                backend=self.numerics.backend,
            )
        model = AcceleratedKMC(
            lattice=self.lattice_model,
            mechanism=self.steps,
            cluster_expansion=self.cluster_expansion,
            temperature=conditions.temperature_k,
            pressure_bar=conditions.total_pressure_bar,
            gas_composition=dict(conditions.gas_mole_fractions),
            random_seed=options.random_seed,
            backend=self.numerics.backend,
        )
        if acceleration.strategy == "none":
            model.set_acceleration_strategy("none")
        elif acceleration.strategy == "rate_rescaling":
            model.set_acceleration_strategy(
                "rate_rescaling",
                RateRescalingConfig(
                    detection_window=acceleration.detection_window,
                    min_events_per_step=acceleration.min_events_per_step,
                    equilibration_threshold=acceleration.equilibration_threshold,
                    max_rescale_factor=acceleration.max_rescale_factor,
                ),
            )
        else:  # compile_lattice_problem validates the canonical strategy boundary.
            raise SchemaValidationError(
                f"unsupported canonical KMC acceleration strategy {acceleration.strategy!r}"
            )
        return model

    def initialize_model_state(
        self,
        model: EventDrivenKMC,
        *,
        initial_state: CompiledLatticeState | None = None,
    ) -> EventDrivenKMC:
        state = self.build_initial_state() if initial_state is None else initial_state
        if state.site_codes is None:
            return model
        if not hasattr(model, "lattice") or not hasattr(model, "_state"):
            raise SchemaValidationError(
                "compiled lattice runtime model does not expose lattice state"
            )
        if _as_int(state.site_codes.size) != model.lattice.size:
            raise SchemaValidationError(
                "compiled lattice initial state size does not match the runtime lattice size"
            )
        model._state = jnp.asarray(state.site_codes, dtype=jnp.int32).reshape(model._state.shape)
        return model


def _compile_meanfield_reactor_contract(
    problem: ProblemDefinition,
) -> MeanfieldReactorContract | None:
    payload = (
        problem.reactor.to_mapping()
        if problem.reactor is not None
        else problem.metadata.get("reactor_contract")
    )
    if not isinstance(payload, dict):
        return None

    reactor_type = str(payload.get("reactor_type", ""))
    reactor_mode = str(payload.get("reactor_mode", ""))
    geometry = payload.get("geometry")
    executable = payload.get("executable")
    gas_state = payload.get("gas_state")
    if not isinstance(geometry, dict):
        geometry = {}
    if not isinstance(executable, dict):
        executable = {}
    if not isinstance(gas_state, dict):
        gas_state = {}

    initial_gas_mole_fractions = gas_state.get("initial_mole_fractions")
    if not isinstance(initial_gas_mole_fractions, dict):
        initial_gas_mole_fractions = None
    else:
        initial_gas_mole_fractions = {
            str(name): _as_float(value) for name, value in initial_gas_mole_fractions.items()
        }

    initial_gas_moles = _initial_gas_moles_from_contract(problem, geometry, gas_state)
    site_loading_mol = _site_loading_mol_from_contract(problem, geometry, executable)
    site_loading_by_site_mol = _site_loading_by_site_mol_from_contract(
        problem,
        geometry,
        executable,
    )
    total_site_loading_mol = _total_site_loading_mol_from_contract(
        site_loading_mol=site_loading_mol,
        site_loading_by_site_mol=site_loading_by_site_mol,
    )

    feed_raw = executable.get("feed_molar_flows")
    feed_molar_flows = (
        {str(k): _as_float(v) for k, v in feed_raw.items()} if isinstance(feed_raw, dict) else None
    )
    inlet_raw = executable.get("inlet_molar_flows")
    inlet_molar_flows = (
        {str(k): _as_float(v) for k, v in inlet_raw.items()}
        if isinstance(inlet_raw, dict)
        else None
    )
    tpd_block = payload.get("tpd")
    if not isinstance(tpd_block, dict):
        fallback_tpd = executable.get("tpd")
        tpd_block = fallback_tpd if isinstance(fallback_tpd, dict) else {}
    enthalpy_raw = executable.get("reaction_enthalpies_ev")
    reaction_enthalpies = (
        {str(k): _as_float(v) for k, v in enthalpy_raw.items()}
        if isinstance(enthalpy_raw, dict)
        else None
    )

    transport_block = payload.get("transport")
    if not isinstance(transport_block, dict):
        fallback_tr = executable.get("transport")
        transport_block = fallback_tr if isinstance(fallback_tr, dict) else None
    else:
        transport_block = deepcopy(transport_block)

    return MeanfieldReactorContract(
        reactor_type=reactor_type,
        reactor_mode=reactor_mode,
        volume_m3=_float_or_none(geometry.get("volume_m3")),
        catalyst_area_per_volume_m_inv=_float_or_none(
            geometry.get("catalyst_area_per_volume_m_inv")
        ),
        initial_gas_mole_fractions=initial_gas_mole_fractions,
        initial_gas_moles=initial_gas_moles,
        site_loading_mol=site_loading_mol,
        total_site_loading_mol=total_site_loading_mol,
        site_loading_by_site_mol=site_loading_by_site_mol,
        residence_time_s=_float_or_none(executable.get("residence_time_s")),
        space_time_s=_float_or_none(executable.get("space_time_s")),
        length_m=_float_or_none(geometry.get("length_m"))
        or _float_or_none(executable.get("length_m")),
        feed_molar_flows=feed_molar_flows,
        inlet_molar_flows=inlet_molar_flows,
        tpd_T_start_k=_float_or_none(tpd_block.get("T_start_k")),
        tpd_T_end_k=_float_or_none(tpd_block.get("T_end_k")),
        tpd_ramp_rate_k_per_s=_float_or_none(tpd_block.get("ramp_rate_k_per_s")),
        reaction_enthalpies_ev=reaction_enthalpies,
        heat_capacity_j_per_mol_k=_float_or_none(executable.get("heat_capacity_j_per_mol_k")),
        molar_density_mol_per_m3=_float_or_none(executable.get("molar_density_mol_per_m3")),
        heat_transfer_coefficient_w_m2_k=_float_or_none(
            executable.get("heat_transfer_coefficient_w_m2_k")
        ),
        wall_temperature_k=_float_or_none(executable.get("wall_temperature_k")),
        transport=transport_block,
    )


def _descriptor_batch_payload(problem: ProblemDefinition) -> dict[str, object] | None:
    if problem.descriptor is not None:
        return problem.descriptor.to_mapping()
    legacy = problem.metadata.get("descriptor_batch")
    return legacy if isinstance(legacy, dict) else None


def _compile_descriptor_runtime_contract(problem: ProblemDefinition) -> dict[str, object] | None:
    import_hints = problem.metadata.get("import_hints")
    descriptor_batch = _descriptor_batch_payload(problem)
    descriptor_space = (
        import_hints.get("descriptor_space") if isinstance(import_hints, dict) else None
    )
    if not isinstance(descriptor_space, dict) and not isinstance(descriptor_batch, dict):
        return None

    contract: dict[str, object] = {}
    if isinstance(descriptor_space, dict):
        contract["descriptor_space"] = deepcopy(descriptor_space)

    if isinstance(descriptor_batch, dict):
        point = descriptor_batch.get("point")
        if isinstance(point, dict):
            contract["point"] = deepcopy(point)
        runtime_projection = descriptor_batch.get("runtime_projection")
        if runtime_projection is not None:
            contract["runtime_projection"] = str(runtime_projection)

        target_species = _descriptor_target_species(descriptor_batch, point)
        if target_species:
            contract["target_species"] = list(target_species)
            projected_override = _descriptor_runtime_projection(problem)
            if projected_override:
                contract["canonical_species_thermo_override"] = projected_override
        condition_projection = _descriptor_condition_projection(problem)
        if condition_projection:
            contract["canonical_condition_override"] = condition_projection

    return contract or None


def _descriptor_condition_projection(problem: ProblemDefinition) -> dict[str, float]:
    descriptor_batch = _descriptor_batch_payload(problem)
    if descriptor_batch is None:
        return {}
    point = descriptor_batch.get("point")
    if not isinstance(point, dict):
        return {}
    descriptor_values = point.get("descriptor_values")
    if not isinstance(descriptor_values, dict):
        return {}

    condition_projection: dict[str, float] = {}
    for raw_name, raw_value in descriptor_values.items():
        name = str(raw_name).strip().lower()
        value = _as_float(raw_value)
        if _is_potential_descriptor_name(name):
            condition_projection.setdefault("potential_v", value)
        if _is_temperature_descriptor_name(name):
            condition_projection.setdefault("temperature_k", value)
    return condition_projection


def _apply_descriptor_condition_projection(
    problem: ProblemDefinition,
    *,
    conditions: ConditionSet,
) -> ConditionSet:
    projection = _descriptor_condition_projection(problem)
    if not projection:
        return conditions
    return ConditionSet(
        temperature_k=_as_float(projection.get("temperature_k", conditions.temperature_k)),
        total_pressure_bar=conditions.total_pressure_bar,
        gas_mole_fractions=dict(conditions.gas_mole_fractions),
        species_activities=dict(conditions.species_activities),
        potential_v=(
            conditions.potential_v
            if "potential_v" not in projection
            else _as_float(projection["potential_v"])
        ),
        ph=conditions.ph,
        metadata=dict(conditions.metadata),
    )


def _descriptor_runtime_projection(problem: ProblemDefinition) -> dict[str, float]:
    descriptor_batch = _descriptor_batch_payload(problem)
    if descriptor_batch is None:
        return {}
    if descriptor_batch.get("runtime_projection") != "canonical_species_thermo_override":
        return {}
    point = descriptor_batch.get("point")
    if not isinstance(point, dict):
        return {}
    descriptor_values = point.get("descriptor_values")
    if not isinstance(descriptor_values, dict):
        return {}
    target_species = _descriptor_target_species(descriptor_batch, point)
    selected = (
        descriptor_values
        if not target_species
        else {name: descriptor_values[name] for name in target_species if name in descriptor_values}
    )
    return {str(name): _as_float(value) for name, value in selected.items()}


def _apply_descriptor_runtime_projection(
    problem: ProblemDefinition,
    species_energy_map: dict[str, float],
) -> dict[str, float]:
    projected_override = _descriptor_runtime_projection(problem)
    if not projected_override:
        return dict(species_energy_map)
    projected = dict(species_energy_map)
    projected.update(projected_override)
    return projected


def _descriptor_target_species(
    descriptor_batch: dict[str, object],
    point: object,
) -> tuple[str, ...]:
    raw_target_species = descriptor_batch.get("target_species")
    if isinstance(raw_target_species, Sequence) and not isinstance(
        raw_target_species, (str, bytes, bytearray)
    ):
        return tuple(str(item) for item in raw_target_species)
    if isinstance(point, dict):
        descriptor_values = point.get("descriptor_values")
        if isinstance(descriptor_values, dict):
            return tuple(str(name) for name in descriptor_values)
    return ()


def _is_potential_descriptor_name(name: str) -> bool:
    normalized = name.strip().lower()
    if "voltage" in normalized or "potential" in normalized:
        return True
    return normalized in {"u", "u_rhe", "u_she", "eta", "overpotential"}


def _is_temperature_descriptor_name(name: str) -> bool:
    normalized = name.strip().lower()
    return "temperature" in normalized or normalized in {"temp", "t"}


def _apply_catmap_electrochemical_species_projection(
    problem: ProblemDefinition,
    species_energy_map: dict[str, float],
    *,
    potential_v: float,
) -> dict[str, float]:
    if not _uses_catmap_simple_electrochemical(problem):
        return dict(species_energy_map)
    projected = dict(species_energy_map)
    if "ele_g" in problem.chemistry.species_by_name:
        projected["ele_g"] = -_as_float(potential_v)
    return projected


def _apply_catmap_simple_electrochemical_runtime_projection(
    problem: ProblemDefinition,
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    potential_v: float,
) -> ThermoKineticParameters:
    if not _uses_catmap_simple_electrochemical(problem):
        return parameters

    species_energies = parameters.species_energies
    species_index = {name: index for index, name in enumerate(network.species_names)}
    if "ele_g" in species_index:
        species_energies = species_energies.at[species_index["ele_g"]].set(-_as_float(potential_v))

    base_activation_energy = parameters.base_activation_energy
    reaction_index = {name: index for index, name in enumerate(network.reaction_labels)}
    electrochem_by_reaction = _electrochem_by_reaction(problem)
    for reaction_name, adjustment in electrochem_by_reaction.items():
        if reaction_name not in reaction_index:
            continue
        transition_state_species = _catmap_simple_transition_state_species(adjustment)
        if transition_state_species is None or transition_state_species not in species_index:
            continue
        beta = _as_float(adjustment.symmetry_factor)
        ts_energy = _as_float(species_energies[species_index[transition_state_species]])
        simple_barrier = ts_energy - _as_float(potential_v) * (1.0 - beta)
        base_activation_energy = base_activation_energy.at[reaction_index[reaction_name]].set(
            max(simple_barrier, 0.0)
        )

    return replace(
        parameters,
        species_energies=species_energies,
        base_activation_energy=base_activation_energy,
    )


def _catmap_simple_transition_state_species(
    adjustment: ElectrochemAdjustment,
) -> str | None:
    catmap_metadata = adjustment.metadata.get("catmap_electrochem")
    if isinstance(catmap_metadata, dict):
        simple_metadata = catmap_metadata.get("catmap_simple_electrochemical")
        if isinstance(simple_metadata, dict):
            raw_species = simple_metadata.get("transition_state_species")
            if isinstance(raw_species, Sequence) and not isinstance(raw_species, (str, bytes)):
                for item in raw_species:
                    species_name = str(item)
                    if _catmap_simple_electrochemical_ts_species_name(species_name):
                        return species_name

    charge_transfer = adjustment.metadata.get("charge_transfer")
    if not isinstance(charge_transfer, dict):
        return None
    chain = charge_transfer.get("meanfield_chain")
    if not isinstance(chain, dict):
        return None
    for key in ("intermediate_states", "chain_states"):
        raw_states = chain.get(key)
        if not isinstance(raw_states, Sequence) or isinstance(raw_states, (str, bytes)):
            continue
        for raw_state in raw_states:
            matched_species = _single_state_species(raw_state)
            if matched_species is not None and _catmap_simple_electrochemical_ts_species_name(
                matched_species
            ):
                return matched_species
    return None


def _single_state_species(raw_state: object) -> str | None:
    if not isinstance(raw_state, Sequence) or isinstance(raw_state, (str, bytes)):
        return None
    if len(raw_state) != 1:
        return None
    item = raw_state[0]
    if not isinstance(item, dict):
        return None
    coefficient = item.get("coefficient", 1)
    try:
        if abs(_as_float(coefficient) - 1.0) > 1.0e-12:
            return None
    except (TypeError, ValueError):
        return None
    species = item.get("species")
    return None if species is None else str(species)


def _catmap_simple_electrochemical_ts_species_name(species_name: str) -> bool:
    normalized = species_name.strip()
    prefix = normalized.split("_", maxsplit=1)[0].lower()
    return "-" in normalized and ("ele" in prefix or "pe" in prefix)


def _uses_catmap_simple_electrochemical(problem: ProblemDefinition) -> bool:
    import_hints = problem.metadata.get("import_hints")
    if isinstance(import_hints, dict):
        catmap_electrochem = import_hints.get("catmap_electrochem")
        if (
            isinstance(catmap_electrochem, dict)
            and catmap_electrochem.get("electrochemical_thermo_mode") == "simple_electrochemical"
        ):
            return True
    for item in problem.thermo.electrochem:
        catmap_electrochem = item.metadata.get("catmap_electrochem")
        if (
            isinstance(catmap_electrochem, dict)
            and catmap_electrochem.get("electrochemical_thermo_mode") == "simple_electrochemical"
        ):
            return True
    return False


def _compile_adsorption_runtime_contract(
    parameter_set: ParameterSet,
) -> dict[str, dict[str, object]]:
    contract: dict[str, dict[str, object]] = {}
    for kinetics in parameter_set.reaction_kinetics:
        payload = kinetics.metadata.get("adsorption_contract")
        if isinstance(payload, dict):
            contract[kinetics.reaction] = deepcopy(payload)
    return contract


def _compile_electrochem_runtime_contract(
    parameter_set: ParameterSet,
) -> dict[str, dict[str, object]]:
    contract: dict[str, dict[str, object]] = {}
    for item in parameter_set.electrochem:
        payload: dict[str, object] = {
            "reaction": item.reaction,
            "electrons_transferred": _as_int(item.electrons_transferred),
            "protons_transferred": _as_int(item.effective_protons_transferred),
            "symmetry_factor": _as_float(item.symmetry_factor),
            "kinetics_model": str(item.kinetics_model),
            "reorganization_energy_ev": (
                None
                if item.reorganization_energy_ev is None
                else _as_float(item.reorganization_energy_ev)
            ),
            "transition_state_dipole_debye": _as_float(item.transition_state_dipole_debye),
            "transition_state_polarizability_debye_per_v": _as_float(
                item.transition_state_polarizability_debye_per_v
            ),
            "pzc_v": _as_float(item.pzc_v),
            "double_layer_thickness_angstrom": _as_float(item.double_layer_thickness_angstrom),
            "reference": item.reference,
        }
        if item.metadata:
            metadata: dict[str, object] = deepcopy(item.metadata)
            payload["metadata"] = metadata
            for key in ("charge_transfer", "potential_descriptor"):
                value = metadata.get(key)
                if isinstance(value, dict):
                    payload[key] = deepcopy(value)
        contract[item.reaction] = payload
    return contract


def _compile_double_layer_runtime_contract(
    parameter_set: ParameterSet,
) -> dict[str, dict[str, object]]:
    return {
        item.species: {
            "species": item.species,
            "dipole_debye": _as_float(item.dipole_debye),
            "polarizability_debye_per_v": _as_float(item.polarizability_debye_per_v),
            "pzc_v": _as_float(item.pzc_v),
            "double_layer_thickness_angstrom": _as_float(item.double_layer_thickness_angstrom),
        }
        for item in parameter_set.double_layer
    }


def serialize_meanfield_reactor_contract(
    contract: MeanfieldReactorContract | None,
) -> dict[str, object] | None:
    """JSON-friendly reactor contract snapshot for runtime metadata."""

    if contract is None:
        return None
    return _reactor_contract_metadata(contract)


def _reactor_contract_metadata(contract: MeanfieldReactorContract) -> dict[str, object]:
    return {
        "reactor_type": contract.reactor_type,
        "reactor_mode": contract.reactor_mode,
        "volume_m3": contract.volume_m3,
        "catalyst_area_per_volume_m_inv": contract.catalyst_area_per_volume_m_inv,
        "initial_gas_mole_fractions": (
            None
            if contract.initial_gas_mole_fractions is None
            else dict(contract.initial_gas_mole_fractions)
        ),
        "initial_gas_moles": (
            None if contract.initial_gas_moles is None else dict(contract.initial_gas_moles)
        ),
        "site_loading_mol": contract.site_loading_mol,
        "total_site_loading_mol": contract.total_site_loading_mol,
        "site_loading_by_site_mol": (
            None
            if contract.site_loading_by_site_mol is None
            else dict(contract.site_loading_by_site_mol)
        ),
        "residence_time_s": contract.residence_time_s,
        "space_time_s": contract.space_time_s,
        "length_m": contract.length_m,
        "feed_molar_flows": (
            None if contract.feed_molar_flows is None else dict(contract.feed_molar_flows)
        ),
        "inlet_molar_flows": (
            None if contract.inlet_molar_flows is None else dict(contract.inlet_molar_flows)
        ),
        "tpd_T_start_k": contract.tpd_T_start_k,
        "tpd_T_end_k": contract.tpd_T_end_k,
        "tpd_ramp_rate_k_per_s": contract.tpd_ramp_rate_k_per_s,
        "reaction_enthalpies_ev": (
            None
            if contract.reaction_enthalpies_ev is None
            else dict(contract.reaction_enthalpies_ev)
        ),
        "heat_capacity_j_per_mol_k": contract.heat_capacity_j_per_mol_k,
        "molar_density_mol_per_m3": contract.molar_density_mol_per_m3,
        "heat_transfer_coefficient_w_m2_k": contract.heat_transfer_coefficient_w_m2_k,
        "wall_temperature_k": contract.wall_temperature_k,
        "transport": None if contract.transport is None else deepcopy(contract.transport),
    }


def _initial_gas_moles_from_contract(
    problem: ProblemDefinition,
    geometry: dict[str, object],
    gas_state: dict[str, object],
) -> dict[str, float] | None:
    volume_m3 = _float_or_none(geometry.get("volume_m3"))
    total_pressure_bar = _float_or_none(gas_state.get("total_pressure_bar"))
    temperature_k = _float_or_none(gas_state.get("temperature_k"))
    initial_mole_fractions = gas_state.get("initial_mole_fractions")
    if (
        volume_m3 is None
        or volume_m3 <= 0.0
        or total_pressure_bar is None
        or total_pressure_bar <= 0.0
        or temperature_k is None
        or temperature_k <= 0.0
        or not isinstance(initial_mole_fractions, dict)
    ):
        return None
    gas_fractions = {str(name): _as_float(value) for name, value in initial_mole_fractions.items()}
    total_fraction = sum(gas_fractions.values())
    if total_fraction <= 0.0:
        return None
    normalized = {name: value / total_fraction for name, value in gas_fractions.items()}
    total_pressure_pa = total_pressure_bar * 1.0e5
    total_moles = (total_pressure_pa * volume_m3) / (GAS_CONSTANT_J * temperature_k)
    return {name: total_moles * fraction for name, fraction in normalized.items()}


def _site_loading_mol_from_contract(
    problem: ProblemDefinition,
    geometry: dict[str, object],
    executable: dict[str, object],
) -> float | None:
    total_site_loading_mol = _float_or_none(executable.get("total_site_loading_mol"))
    if total_site_loading_mol is not None and total_site_loading_mol > 0.0:
        return total_site_loading_mol

    site_loading_mol = _float_or_none(executable.get("site_loading_mol"))
    if site_loading_mol is not None and site_loading_mol > 0.0:
        return site_loading_mol

    site_loading_by_site_mol = _site_loading_by_site_mol_from_contract(
        problem,
        geometry,
        executable,
    )
    if site_loading_by_site_mol:
        total_loading = sum(site_loading_by_site_mol.values())
        if math.isfinite(total_loading) and total_loading > 0.0:
            return _as_float(total_loading)

    loading_by_site = _site_loading_by_site_mol_from_geometry(problem, geometry)
    if loading_by_site:
        total_loading = sum(loading_by_site.values())
        if math.isfinite(total_loading) and total_loading > 0.0:
            return _as_float(total_loading)

    return None


def _site_loading_by_site_mol_from_contract(
    problem: ProblemDefinition,
    geometry: dict[str, object],
    executable: dict[str, object],
) -> dict[str, float] | None:
    raw = executable.get("site_loading_by_site_mol")
    if isinstance(raw, dict):
        loading_by_site = {
            str(site): _as_float(loading)
            for site, loading in raw.items()
            if _float_or_none(loading) is not None and _as_float(loading) > 0.0
        }
        if loading_by_site:
            return loading_by_site
    return _site_loading_by_site_mol_from_geometry(problem, geometry)


def _site_loading_by_site_mol_from_geometry(
    problem: ProblemDefinition,
    geometry: dict[str, object],
) -> dict[str, float] | None:
    volume_m3 = _float_or_none(geometry.get("volume_m3"))
    catalyst_area_per_volume_m_inv = _float_or_none(geometry.get("catalyst_area_per_volume_m_inv"))
    if volume_m3 is None or volume_m3 <= 0.0:
        return None
    if catalyst_area_per_volume_m_inv is None or catalyst_area_per_volume_m_inv <= 0.0:
        return None

    loading_by_site = {
        site.name: volume_m3 * catalyst_area_per_volume_m_inv * _as_float(site.site_density_mol_m2)
        for site in problem.chemistry.sites
        if site.site_density_mol_m2 is not None and site.site_density_mol_m2 > 0.0
    }
    if not loading_by_site:
        return None
    return loading_by_site


def _total_site_loading_mol_from_contract(
    *,
    site_loading_mol: float | None,
    site_loading_by_site_mol: dict[str, float] | None,
) -> float | None:
    if site_loading_by_site_mol:
        total_loading = sum(site_loading_by_site_mol.values())
        if math.isfinite(total_loading) and total_loading > 0.0:
            return _as_float(total_loading)
    if site_loading_mol is None or site_loading_mol <= 0.0:
        return None
    return _as_float(site_loading_mol)
