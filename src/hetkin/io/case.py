#!/usr/bin/env python3
"""
Description: Case-directory scaffolding helpers for canonical HetKin runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hetkin.io.runtime_overrides import HetkinCarOverrides, write_runtime_yaml
from hetkin.schema import (
    ConditionSet,
    InitialState,
    LatticeModelDef,
    LatticeNumerics,
    LatticeStateInit,
    MeanfieldNumerics,
    MeanfieldStateInit,
    MechanismDef,
    ParameterSet,
    ProblemDefinition,
    ReactionDef,
    ReactionKinetics,
    SolveMode,
    SolverFamily,
    SolverRequest,
    SpeciesDef,
    SpeciesPhase,
    SpeciesThermo,
    StoichTerm,
)
from hetkin.schema.serde import write_schema_payload


@dataclass(frozen=True, slots=True)
class CaseScaffoldResult:
    """Created paths for one scaffolded case directory."""

    case_root: Path
    problem_path: Path
    runtime_path: Path
    out_dir: Path


def init_case_directory(
    case_root: str | Path,
    *,
    fmt: str = "yaml",
    family: str = "meanfield",
    mode: str | None = None,
    name: str | None = None,
    force: bool = False,
) -> CaseScaffoldResult:
    """Create one runnable case directory with canonical problem + runtime overrides."""

    root = Path(case_root)
    normalized_format = _normalize_problem_format(fmt)
    solver_family, solve_mode = _normalize_case_template(family=family, mode=mode)
    problem_name = _normalize_problem_name(
        name if name is not None else (root.name or "hetkin_case")
    )
    problem_filename = f"problem.{normalized_format}"
    problem_path = root / problem_filename
    runtime_path = root / "runtime.yaml"
    out_dir = root / "OUT"

    conflicting_paths = [path for path in (problem_path, runtime_path) if path.exists()]
    if conflicting_paths and not force:
        joined = ", ".join(str(path) for path in conflicting_paths)
        raise FileExistsError(
            f"refusing to overwrite existing case files without --force: {joined}"
        )

    root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_schema_payload(
        _build_template_problem(problem_name, family=solver_family, mode=solve_mode),
        problem_path,
        fmt=normalized_format,
    )
    overrides = _build_template_runtime_overrides(family=solver_family, mode=solve_mode)
    write_runtime_yaml(runtime_path, overrides)

    return CaseScaffoldResult(
        case_root=root,
        problem_path=problem_path,
        runtime_path=runtime_path,
        out_dir=out_dir,
    )


def _normalize_problem_format(fmt: str) -> str:
    normalized = fmt.strip().lower()
    if normalized == "yml":
        return "yaml"
    if normalized in {"yaml", "json"}:
        return normalized
    raise ValueError(f"unsupported case format: {fmt!r}")


def _normalize_problem_name(raw_name: str) -> str:
    name = raw_name.strip() or "hetkin_case"
    return "".join(
        character if character.isalnum() or character in {"_", "-"} else "_" for character in name
    )


def _normalize_case_template(
    *,
    family: str,
    mode: str | None,
) -> tuple[SolverFamily, SolveMode]:
    solver_family = SolverFamily(family.strip().lower())
    if mode is None:
        if solver_family is SolverFamily.MEANFIELD:
            return solver_family, SolveMode.STEADY_STATE
        return solver_family, SolveMode.TRAJECTORY

    solve_mode = SolveMode(mode.strip().lower())
    if solver_family is SolverFamily.MEANFIELD and solve_mode is SolveMode.TRAJECTORY:
        raise ValueError("meanfield init-case supports steady_state or transient modes only")
    if solver_family is SolverFamily.LATTICE_KMC and solve_mode is not SolveMode.TRAJECTORY:
        raise ValueError(
            "lattice_kmc init-case currently supports trajectory mode only because `hetkin run` "
            "executes lattice cases in trajectory mode only"
        )
    return solver_family, solve_mode


def _build_template_problem(
    problem_name: str,
    *,
    family: SolverFamily,
    mode: SolveMode,
) -> ProblemDefinition:
    if family is SolverFamily.LATTICE_KMC:
        return _build_lattice_template_problem(problem_name, mode=mode)
    return _build_meanfield_template_problem(problem_name, mode=mode)


def _langmuir_species() -> tuple[SpeciesDef, SpeciesDef, SpeciesDef]:
    """Species of the CO adsorption template, with the formulas of the balance check."""

    return (
        SpeciesDef(name="*", phase=SpeciesPhase.SITE, formula="*"),
        SpeciesDef(name="CO", phase=SpeciesPhase.GAS, formula="CO"),
        SpeciesDef(name="CO*", phase=SpeciesPhase.SURFACE, formula="CO"),
    )


def _build_meanfield_template_problem(
    problem_name: str,
    *,
    mode: SolveMode,
) -> ProblemDefinition:
    numerics = (
        MeanfieldNumerics(transient_end_time_s=1.0e-4, transient_time_points=32)
        if mode is SolveMode.TRANSIENT
        else MeanfieldNumerics()
    )
    return ProblemDefinition(
        name=problem_name,
        chemistry=MechanismDef(
            species=_langmuir_species(),
            reactions=(
                ReactionDef(
                    name="CO_adsorption",
                    reactants=(StoichTerm("CO"), StoichTerm("*")),
                    products=(StoichTerm("CO*"),),
                    reversible=True,
                ),
            ),
        ),
        # Reversible Langmuir adsorption with an interior steady state
        # (theta_CO* ~ 0.76 at 500 K / 1 bar CO): the steady state must sit
        # strictly inside the coverage simplex.  The earlier irreversible
        # template only had a boundary "root" (vacancy -> 0, |F|/S == 1 at
        # every positive vacancy), which the flux-scaled acceptance criterion
        # correctly refuses to certify -- the hello-world case must showcase
        # a converged solve, not a tolerated boundary state.
        #
        # Only the forward kinetics are stated.  The reverse rate follows
        # from the species thermo, so the template meets detailed balance by
        # construction at every temperature and compiles without a warning.
        thermo=ParameterSet(
            name=f"{problem_name}_thermo",
            species_thermo=(
                SpeciesThermo(species="*", formation_energy_ev=0.0),
                SpeciesThermo(species="CO", formation_energy_ev=0.0),
                SpeciesThermo(species="CO*", formation_energy_ev=-0.05),
            ),
            reaction_kinetics=(
                ReactionKinetics(
                    reaction="CO_adsorption",
                    barrier_ev=0.0,
                    prefactor=1.0e3,
                ),
            ),
        ),
        conditions=ConditionSet(
            temperature_k=500.0,
            total_pressure_bar=1.0,
            gas_mole_fractions={"CO": 1.0},
        ),
        solver=SolverRequest(
            family=SolverFamily.MEANFIELD,
            mode=mode,
            meanfield=numerics,
        ),
        initial_state=InitialState(
            meanfield=MeanfieldStateInit(surface_coverages={"CO*": 0.05}),
        ),
    )


def _build_lattice_template_problem(
    problem_name: str,
    *,
    mode: SolveMode,
) -> ProblemDefinition:
    return ProblemDefinition(
        name=problem_name,
        chemistry=MechanismDef(
            species=_langmuir_species(),
            reactions=(
                ReactionDef(
                    name="CO_adsorption",
                    reactants=(StoichTerm("CO"), StoichTerm("*")),
                    products=(StoichTerm("CO*"),),
                    reversible=False,
                ),
            ),
        ),
        thermo=ParameterSet(
            name=f"{problem_name}_thermo",
            reaction_kinetics=(
                ReactionKinetics(reaction="CO_adsorption", barrier_ev=0.0, prefactor=1.0),
            ),
        ),
        conditions=ConditionSet(
            temperature_k=500.0,
            total_pressure_bar=1.0,
            gas_mole_fractions={"CO": 1.0},
        ),
        solver=SolverRequest(
            family=SolverFamily.LATTICE_KMC,
            mode=mode,
            lattice=LatticeNumerics(
                max_events=200,
                random_seed=1,
                sampling_interval=20,
                warmup_events=0,
            ),
        ),
        lattice=LatticeModelDef(topology="rectangular"),
        initial_state=InitialState(
            lattice=LatticeStateInit(
                shape=(4, 4),
                occupancy_counts={"CO*": 1},
                random_seed=1,
            ),
        ),
    )


def _build_template_runtime_overrides(
    *,
    family: SolverFamily,
    mode: SolveMode,
) -> HetkinCarOverrides:
    meanfield_updates: dict[str, object] = {}
    lattice_updates: dict[str, object] = {}
    if family is SolverFamily.MEANFIELD and mode is SolveMode.TRANSIENT:
        meanfield_updates = {
            "transient_end_time_s": 1.0e-4,
            "transient_time_points": 32,
        }
    if family is SolverFamily.LATTICE_KMC:
        lattice_updates = {
            "max_events": 200,
            "random_seed": 1,
            "sampling_interval": 20,
            "warmup_events": 0,
        }

    return HetkinCarOverrides(
        condition_updates={
            "temperature_k": 500.0,
            "total_pressure_bar": 1.0,
            "gas_mole_fractions": {"CO": 1.0},
        },
        mode=mode,
        meanfield_updates=meanfield_updates,
        lattice_updates=lattice_updates,
        write_canonical_output=True,
        write_summary=True,
        write_artifacts=True,
        output_format="json",
    )


__all__ = ["CaseScaffoldResult", "init_case_directory"]
