#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical schema layer for chemistry, thermo, conditions, solver, and outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chemistry import (
    MechanismDef,
    MultidentateSpeciesDef,
    ReactionDef,
    ReactionPatternDef,
    ReactionPatternEdgeDef,
    ReactionPatternNodeDef,
    SiteDef,
    SpeciesDef,
    SpeciesPhase,
    StoichTerm,
)
from .conditions import (
    ConditionSet,
    DescriptorBatchDef,
    ExperimentGrid,
    InitialState,
    LatticeStateInit,
    MeanfieldStateInit,
    PolarizationSweepDef,
    SweepAxis,
)
from .design import DesignDefinition, DesignObjective, DesignVariableSpec
from .experiment import ExperimentDefinition
from .inference import InferenceDefinition, InferenceMethod, InferenceParameterSpec
from .lattice import (
    ClusterTermDef,
    ExplicitNeighborDef,
    LatticeModelDef,
    LatticeSiteTypeDef,
    NanoparticleModelDef,
    PairInteractionDef,
)
from .observation import (
    NoiseKind,
    NoiseModelSpec,
    NoiseSpec,
    ObservationChannel,
    ObservationChannelSpec,
)
from .outputs import (
    KMCSteadyStateResult as KMCSteadyStateResult,
    KMCTrajectoryFrame,
    KMCTrajectoryResult,
    OutputRequest,
    PolarizationCurveResult,
    ReactorProfileResult,
    RunMetadata,
    SteadyStateResult,
    TransientResult,
)
from .parameters import (
    DistributionKind,
    DistributionSpec,
    ParameterSourceKind,
    ParameterValue,
)
from .protocol import (
    ConstantProtocol,
    FeedProtocol,
    FileDrivenProtocol,
    FlowProtocol,
    IsotopeProtocol,
    LinearRampProtocol,
    PeriodicProtocol,
    PhProtocol,
    PiecewiseConstantProtocol,
    PotentialProtocol,
    PressureProtocol,
    ProtocolDefinition,
    ProtocolSpec,
    ProtocolValue,
    ProtocolWrapper,
    SplineProtocol,
    TemperatureProtocol,
    protocol_from_mapping,
    protocol_to_mapping,
    protocol_wrapper_from_mapping,
    protocol_wrapper_to_mapping,
)
from .reactor import (
    FlowDevice,
    FlowDeviceType,
    ReactorContractDef,
    ReactorNetworkDef,
    ReactorNode,
    ReactorNodeType,
    reactor_network_from_dict,
    reactor_network_to_dict,
)
from .serde import (
    CaseMigrationReport,
    dump_schema_payload,
    load_problem_definition,
    load_problem_definition_json,
    load_problem_definition_path,
    load_problem_definition_yaml,
    migrate_case_directory,
    migrate_problem_definition_path,
    write_schema_payload,
)
from .solver import (
    KmcAccelerationDef,
    KMCSteadyStateOptions as KMCSteadyStateOptions,
    LatticeNumerics,
    MeanfieldNumerics,
    ReactorEnergyOptions,
    SolveMode,
    SolverFamily,
    SolverRequest,
)
from .study import (
    STUDY_SCHEMA_VERSION,
    StudyDefinition,
    StudyValidationReport,
    ValidationIssue,
    ValidationSeverity,
    load_study,
    load_study_json,
    load_study_yaml,
    study_from_mapping,
    study_to_mapping,
    validate_study,
    write_study,
    write_study_json,
    write_study_yaml,
)
from .thermo import (
    DoubleLayerCorrection,
    ElectrochemAdjustment,
    HBondCorrection,
    ParameterSet,
    ReactionKinetics,
    SpeciesThermo,
    ThermoEvaluator,
    ThermoSource,
    TransitionStateScaling,
)
from .validation import (
    CURRENT_SCHEMA_VERSION,
    SUPPORTED_INPUT_SCHEMA_VERSIONS,
    SchemaMigrationError,
    SchemaMigrationReport,
    SchemaValidationError,
    ValidationPolicy,
    copy_metadata,
    ensure_current_schema_version,
    ensure_integer,
    ensure_kinetics_complete,
    ensure_known_refs,
    ensure_non_empty_name,
    migrate_problem_payload,
    normalize_validation_policy,
)

SCHEMA_VERSION = CURRENT_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class ProblemDefinition:
    """Canonical input object for one reproducible MKM or KMC problem."""

    name: str
    chemistry: MechanismDef
    thermo: ParameterSet
    conditions: ConditionSet | ExperimentGrid
    solver: SolverRequest
    reactor: ReactorContractDef | None = None
    polarization: PolarizationSweepDef | None = None
    descriptor: DescriptorBatchDef | None = None
    reactor_network: ReactorNetworkDef | None = None
    lattice: LatticeModelDef | None = None
    initial_state: InitialState | None = None
    outputs: OutputRequest = field(default_factory=OutputRequest)
    metadata: dict[str, object] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    physics_policy: ValidationPolicy = ValidationPolicy.WARN

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("problem", self.name))
        object.__setattr__(
            self,
            "schema_version",
            ensure_current_schema_version(self.schema_version),
        )
        metadata = copy_metadata(self.metadata, field_name=f"problem metadata for {self.name!r}")
        reactor = self.reactor
        raw_reactor = metadata.get("reactor_contract")
        if reactor is None and isinstance(raw_reactor, dict):
            reactor = ReactorContractDef.from_mapping(raw_reactor)
        if reactor is not None:
            metadata.setdefault("reactor_contract", reactor.to_mapping())
            object.__setattr__(self, "reactor", reactor)

        polarization = self.polarization
        raw_polarization = metadata.get("polarization_sweep")
        if polarization is None and isinstance(raw_polarization, dict):
            polarization = PolarizationSweepDef.from_mapping(raw_polarization)
        if polarization is not None:
            metadata.setdefault("polarization_sweep", polarization.to_mapping())
            object.__setattr__(self, "polarization", polarization)

        descriptor = self.descriptor
        raw_descriptor = metadata.get("descriptor_batch")
        if descriptor is None and isinstance(raw_descriptor, dict):
            descriptor = DescriptorBatchDef.from_mapping(raw_descriptor)
        if descriptor is not None:
            metadata.setdefault("descriptor_batch", descriptor.to_mapping())
            object.__setattr__(self, "descriptor", descriptor)

        reactor_network = self.reactor_network
        raw_network = metadata.get("reactor_network")
        if reactor_network is None and isinstance(raw_network, dict):
            reactor_network = reactor_network_from_dict(raw_network)
        if reactor_network is not None:
            metadata.setdefault("reactor_network", reactor_network_to_dict(reactor_network))
            object.__setattr__(self, "reactor_network", reactor_network)

        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(
            self,
            "physics_policy",
            normalize_validation_policy(self.physics_policy),
        )
        _validate_problem_definition(self)

    @property
    def is_meanfield(self) -> bool:
        return self.solver.family is SolverFamily.MEANFIELD

    @property
    def is_lattice(self) -> bool:
        return self.solver.family is SolverFamily.LATTICE_KMC


def _validate_problem_definition(problem: ProblemDefinition) -> None:
    species_by_name = problem.chemistry.species_by_name
    species_names = set(species_by_name)
    reaction_names = set(problem.chemistry.reactions_by_name)

    ensure_known_refs(
        "parameter species",
        (item.species for item in problem.thermo.species_thermo),
        species_names,
    )
    ensure_known_refs(
        "kinetic reaction",
        (item.reaction for item in problem.thermo.reaction_kinetics),
        reaction_names,
    )
    ensure_kinetics_complete(
        reaction_names,
        (item.reaction for item in problem.thermo.reaction_kinetics),
        strict=problem.physics_policy is ValidationPolicy.STRICT,
    )
    ensure_known_refs(
        "electrochem reaction",
        (item.reaction for item in problem.thermo.electrochem),
        reaction_names,
    )
    ensure_known_refs(
        "transition state scaling reaction",
        (item.reaction for item in problem.thermo.transition_state_scaling),
        reaction_names,
    )
    transition_state_species: list[str] = []
    for scaling in problem.thermo.transition_state_scaling:
        transition_state_species.extend(scaling.coefficients)
    ensure_known_refs(
        "transition state scaling species",
        transition_state_species,
        species_names,
    )

    if isinstance(problem.conditions, ConditionSet):
        ensure_known_refs(
            "gas condition species",
            problem.conditions.gas_mole_fractions,
            species_names,
        )
        ensure_known_refs(
            "activity species",
            problem.conditions.species_activities,
            species_names,
        )
    else:
        ensure_known_refs(
            "gas condition species",
            problem.conditions.base_conditions.gas_mole_fractions,
            species_names,
        )
        ensure_known_refs(
            "activity species",
            problem.conditions.base_conditions.species_activities,
            species_names,
        )

    if problem.initial_state is not None and problem.initial_state.meanfield is not None:
        ensure_known_refs(
            "meanfield surface species",
            problem.initial_state.meanfield.surface_coverages,
            species_names,
        )
        ensure_known_refs(
            "meanfield gas species",
            problem.initial_state.meanfield.gas_partial_pressures_bar,
            species_names,
        )

    if problem.initial_state is not None and problem.initial_state.lattice is not None:
        ensure_known_refs(
            "lattice occupancy species",
            problem.initial_state.lattice.occupancy_counts,
            species_names,
        )
        ensure_known_refs(
            "lattice site species",
            problem.initial_state.lattice.site_species,
            species_names,
        )

    if problem.polarization is not None and problem.solver.mode is not SolveMode.POLARIZATION:
        raise SchemaValidationError("polarization contract requires solver mode 'polarization'")
    if problem.solver.mode is SolveMode.POLARIZATION and problem.polarization is None:
        raise SchemaValidationError(
            "polarization mode requires a typed ProblemDefinition.polarization contract"
        )
    if problem.reactor_network is not None and problem.solver.mode is not SolveMode.REACTOR_PROFILE:
        raise SchemaValidationError(
            "reactor_network contract requires solver mode 'reactor_profile'"
        )
    if problem.reactor is not None and problem.solver.mode not in {
        SolveMode.TRANSIENT,
        SolveMode.REACTOR_PROFILE,
    }:
        raise SchemaValidationError("reactor contract requires transient or reactor_profile mode")

    if problem.solver.family is SolverFamily.MEANFIELD:
        if problem.initial_state is not None and problem.initial_state.lattice is not None:
            raise SchemaValidationError("meanfield problem must not provide lattice initial state")
        if problem.lattice is not None:
            raise SchemaValidationError("meanfield problem must not provide a lattice model")
    if problem.solver.family is SolverFamily.LATTICE_KMC:
        if any(
            value is not None
            for value in (
                problem.reactor,
                problem.polarization,
                problem.descriptor,
                problem.reactor_network,
            )
        ):
            raise SchemaValidationError(
                "lattice problem must not define meanfield reactor/polarization/descriptor contracts"
            )
        if problem.initial_state is not None and problem.initial_state.meanfield is not None:
            raise SchemaValidationError("lattice problem must not provide meanfield initial state")
        if problem.lattice is None:
            raise SchemaValidationError("lattice problem must define a lattice model")
        surface_species_names = {
            name for name, item in species_by_name.items() if item.phase is SpeciesPhase.SURFACE
        }
        for reaction in problem.chemistry.reactions:
            lattice_arity = _reaction_lattice_reactant_arity(reaction, species_by_name)
            # Reactions with 3+ sites are allowed if a pattern is provided
            if lattice_arity not in {1, 2} and reaction.pattern is None:
                raise SchemaValidationError(
                    f"reaction {reaction.name!r} must consume one or two lattice participants "
                    f"(or provide a pattern for 3+ site reactions); got {lattice_arity}"
                )
            if reaction.site_types is not None and len(reaction.site_types) != lattice_arity:
                raise SchemaValidationError(
                    f"reaction {reaction.name!r} site_types length must match lattice reactant "
                    f"arity {lattice_arity}"
                )
        _is_multisite_topology = (
            problem.lattice.topology == "custom"
            or problem.lattice.topology.startswith("nanoparticle_")
        )
        if problem.lattice.topology == "custom":
            lattice_site_types = {item.name for item in problem.lattice.site_types}
            for reaction in problem.chemistry.reactions:
                if reaction.site_types is not None:
                    ensure_known_refs(
                        "reaction lattice site type",
                        reaction.site_types,
                        lattice_site_types,
                    )
        elif problem.lattice.topology.startswith("nanoparticle_"):
            # Nanoparticle topologies have site types assigned at runtime;
            # we cannot validate reaction site_types at schema time.
            pass
        else:
            for reaction in problem.chemistry.reactions:
                if reaction.site_types is not None:
                    raise SchemaValidationError(
                        f"reaction {reaction.name!r} site_types require a custom multi-site lattice model"
                    )
        ensure_known_refs(
            "pair interaction surface species",
            [item.left_species for item in problem.lattice.pair_interactions],
            surface_species_names,
        )
        ensure_known_refs(
            "pair interaction surface species",
            [item.right_species for item in problem.lattice.pair_interactions],
            surface_species_names,
        )
        for cluster in problem.lattice.cluster_terms:
            ensure_known_refs(
                "cluster interaction surface species",
                cluster.species,
                surface_species_names,
            )
            if cluster.site_types is not None:
                if not _is_multisite_topology:
                    raise SchemaValidationError(
                        "cluster interaction site_types require a custom multi-site lattice model"
                    )
                lattice_site_types = {item.name for item in problem.lattice.site_types}
                ensure_known_refs(
                    "cluster interaction site type",
                    [item for item in cluster.site_types if item is not None],
                    lattice_site_types,
                )


def _reaction_lattice_reactant_arity(
    reaction: ReactionDef,
    species_by_name: dict[str, SpeciesDef],
) -> int:
    arity = 0
    for term in reaction.reactants:
        phase = species_by_name[term.species].phase
        if phase in {SpeciesPhase.SITE, SpeciesPhase.SURFACE}:
            arity += ensure_integer(term.coefficient, field_name="lattice reactant coefficient")
    return arity


__all__ = [
    "CaseMigrationReport",
    "ConditionSet",
    "ConstantProtocol",
    "DesignDefinition",
    "DesignObjective",
    "DesignVariableSpec",
    "DescriptorBatchDef",
    "DistributionKind",
    "DistributionSpec",
    "ClusterTermDef",
    "DoubleLayerCorrection",
    "ElectrochemAdjustment",
    "ExperimentDefinition",
    "ExperimentGrid",
    "FeedProtocol",
    "FileDrivenProtocol",
    "FlowDevice",
    "FlowDeviceType",
    "FlowProtocol",
    "HBondCorrection",
    "InferenceDefinition",
    "InferenceMethod",
    "InferenceParameterSpec",
    "InitialState",
    "IsotopeProtocol",
    "KMCSteadyStateOptions",
    "KMCSteadyStateResult",
    "KMCTrajectoryFrame",
    "KMCTrajectoryResult",
    "KmcAccelerationDef",
    "ExplicitNeighborDef",
    "LatticeModelDef",
    "LatticeNumerics",
    "LatticeSiteTypeDef",
    "LatticeStateInit",
    "LinearRampProtocol",
    "PhProtocol",
    "MeanfieldNumerics",
    "MeanfieldStateInit",
    "MechanismDef",
    "MultidentateSpeciesDef",
    "NanoparticleModelDef",
    "NoiseKind",
    "NoiseModelSpec",
    "NoiseSpec",
    "ObservationChannel",
    "ObservationChannelSpec",
    "OutputRequest",
    "PairInteractionDef",
    "ParameterSet",
    "ParameterSourceKind",
    "ParameterValue",
    "PeriodicProtocol",
    "PiecewiseConstantProtocol",
    "PolarizationCurveResult",
    "PolarizationSweepDef",
    "PotentialProtocol",
    "PressureProtocol",
    "ProblemDefinition",
    "ProtocolDefinition",
    "ProtocolSpec",
    "ProtocolValue",
    "ProtocolWrapper",
    "ReactionDef",
    "ReactionKinetics",
    "ReactionPatternDef",
    "ReactionPatternEdgeDef",
    "ReactionPatternNodeDef",
    "ReactorContractDef",
    "ReactorEnergyOptions",
    "ReactorNetworkDef",
    "ReactorNode",
    "ReactorNodeType",
    "ReactorProfileResult",
    "RunMetadata",
    "SCHEMA_VERSION",
    "STUDY_SCHEMA_VERSION",
    "SUPPORTED_INPUT_SCHEMA_VERSIONS",
    "SchemaMigrationError",
    "SchemaMigrationReport",
    "SchemaValidationError",
    "SiteDef",
    "SolveMode",
    "SolverFamily",
    "SolverRequest",
    "SpeciesDef",
    "SpeciesPhase",
    "SpeciesThermo",
    "SplineProtocol",
    "SteadyStateResult",
    "StoichTerm",
    "StudyDefinition",
    "StudyValidationReport",
    "SweepAxis",
    "TemperatureProtocol",
    "ThermoEvaluator",
    "ThermoSource",
    "TransientResult",
    "TransitionStateScaling",
    "ValidationIssue",
    "ValidationPolicy",
    "ValidationSeverity",
    "dump_schema_payload",
    "load_problem_definition",
    "load_problem_definition_json",
    "load_problem_definition_path",
    "load_problem_definition_yaml",
    "load_study",
    "load_study_json",
    "load_study_yaml",
    "migrate_case_directory",
    "migrate_problem_definition_path",
    "migrate_problem_payload",
    "protocol_from_mapping",
    "protocol_to_mapping",
    "protocol_wrapper_from_mapping",
    "protocol_wrapper_to_mapping",
    "study_from_mapping",
    "study_to_mapping",
    "validate_study",
    "write_schema_payload",
    "write_study",
    "write_study_json",
    "write_study_yaml",
]
