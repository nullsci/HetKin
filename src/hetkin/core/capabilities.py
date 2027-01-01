#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Stable capability and reporting contracts for release-facing documentation.

The goal of this module is intentionally narrow:

- freeze the public support matrix in one place
- provide the blocked-benchmark taxonomy used by reporting
- keep release wording consistent across docs, reports, and tests

It is not a schema layer and it is not a runtime feature registry.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CapabilityEntry:
    """One public-facing capability claim for a solver family."""

    family: str
    capability: str
    contract_level: str
    status: str
    note: str


CAPABILITY_MATRIX: tuple[CapabilityEntry, ...] = (
    CapabilityEntry(
        family="mean-field",
        capability="steady-state",
        contract_level="first_class",
        status="supported",
        note=(
            "Primary path: compile -> prepare_run -> run; default deterministic "
            "log-ratio steady-state core (z_i = ln(theta_i / theta_*), analytic "
            "vacancy reconstruction down to e^-680, four structured cold starts, "
            "inverse-temperature homotopy, chemical-reachability masking, "
            "equilibrated LU/SVD solves, and flux-scaled acceptance rho <= 1 with "
            "C0 = 1e6) plus vmapped solve_steady_state_batch_log_ratio; legacy "
            "numbers-space modes (numbers_squared / numbers_exponential) remain "
            "available for backward compatibility."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="transient",
        contract_level="first_class",
        status="supported",
        note="Supported through the same compile/execution contract as steady-state.",
    ),
    CapabilityEntry(
        family="mean-field",
        capability="reactor profile",
        contract_level="first_class",
        status="supported",
        note=(
            "Mean-field reactor_profile supports isothermal batch/CSTR/PFR, batch TPD ramps, "
            "and nonadiabatic PFR energy balance; CLI accepts --reactor-type override against "
            "ProblemDefinition.reactor (with a legacy metadata mirror during v0.1 migration)."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="1D mass transfer & washcoat coupling",
        contract_level="first_class",
        status="supported",
        note=(
            "PlugFlowReactor and ContinuousStirredTankReactor provide external film mass "
            "transfer (Carberry numbers), 1D axial dispersion (Scharfetter-Gummel FVM, "
            "Danckwerts BCs), 1D porous washcoats (slab/cylinder/sphere), and 1+1D multiscale "
            "PFR + washcoat coupling; validated against 1D PDE grid convergence (O(h^2) on "
            "the PFR and washcoat branches) and closed-form reactor limits."
        ),
    ),
    CapabilityEntry(
        family="transport",
        capability="1D finite-volume transport & equilibria",
        contract_level="first_class",
        status="supported",
        note=(
            "FiniteVolumeGrid1D and FiniteVolumeTransport1D implement conservative 1D "
            "diffusion, advection, Nernst-Planck migration, Robin/Dirichlet/surface BCs, "
            "GasDiffusionLayer, and fast acid-base/carbonate equilibria; validated against "
            "analytic diffusion/equilibria solutions, an independent SciPy solve_bvp "
            "reference, and 1D PDE grid convergence."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="polarization / Tafel analysis",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "SolveMode.POLARIZATION runs ProblemDefinition.polarization on "
            "ElectrochemicalMicrokineticModel with optional Tafel window fields."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="electrochem adjustment",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "Potential-consistent reaction-level barrier-shift bridge layered on the "
            "mean-field runtime; not a full electrochemical solver family."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="SSITKA isotope-switch transients",
        contract_level="experimental",
        status="supported",
        note=(
            "IsotopeSwitchExperiment drives the transient solver through a label-switch "
            "protocol (Shannon & Goodwin 1995) with stationary label fractions, "
            "inventory tracking, and optional gas-reservoir control."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="traced condition batch",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "MicrokineticModel.solve_steady_state_condition_batch lifts temperature, "
            "partial pressures, kinetic parameters (shared or per-condition pytrees), "
            "and a shared initial guess to traced inputs of one jitted vmap kernel, so "
            "sweeps compile once and reuse; convergence uses the eager pipeline's "
            "two-tier rule (absolute tolerance or relative flux-scale), optional "
            "per-reaction net rates attach to the result, and solver_method / "
            "continuation chunks support warm-started branch tracking. When "
            "fallback_on_high_residual=True (default), non-converged or non-finite rows "
            "are retried host-side with neighbor continuation seeding, "
            "_ode_steady_state_fallback relaxation, and Newton polish; setting "
            "fallback_on_high_residual=False isolates the pure traced kernel, where stiff "
            "multi-branch systems may select a different steady-state branch than "
            "continuation-based reference tools."
        ),
    ),
    CapabilityEntry(
        family="study workflow",
        capability="protocol-coupled forward model",
        contract_level="experimental",
        status="supported",
        note=(
            "Study protocols drive the mean-field study forward model without "
            "recompilation: temperature (absolute kelvin), feed / gas mole fractions "
            "(per-species, resolved against the model total pressure), dynamic pH, and "
            "potential protocols supporting non-PCET proton/electron transfer, dynamic "
            "species and transition-state double-layer Stark shifts, Butler-Volmer, Marcus, "
            "and Marcus-Hush-Chidsey kinetics, transient Randles RC (uncompensated "
            "resistance and double-layer capacitance) with capacitive scan-rate current, and "
            "bidirectional EDL/boundary-layer plus surface-dynamics coupling. The MAP/Laplace "
            "fit and Laplace-seeded posterior sampling operate over the protocol-coupled "
            "likelihood; studies without matching protocols keep the baked conditions."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="multi-surface-phase model",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "MultiPhaseModel couples parallel surface phases with per-phase site "
            "fractions, densities, and energy shifts through one composite "
            "steady-state solve; validated in the single-phase limit and against "
            "the analytic phase-equilibrium coverage (no external parity). "
            "Interphase exchange is not modeled."
        ),
    ),
    CapabilityEntry(
        family="mean-field",
        capability="assembled reactor network",
        contract_level="experimental",
        status="supported",
        note=(
            "ReactorNetwork assembles isothermal CSTR/PFR/batch nodes into one "
            "time-domain solve with molar-flow coupling; identical topologies and "
            "integration windows reuse one outer-jitted Diffrax kernel across dynamic "
            "thermokinetic parameter arrays. pfr_as_cstr_chain is a validation-only "
            "expansion and no external-tool parity is claimed."
        ),
    ),
    CapabilityEntry(
        family="orchestration",
        capability="recoverable batch and sweep runner",
        contract_level="first_class",
        status="supported",
        note=(
            "`hetkin batch` and `hetkin sweep run/status` share lock/result_index/collation; "
            "batch map kinds include descriptor, explicit_case, electrochem_polarization_batch, "
            "parameter_sweep_batch, and sensitivity_batch; descriptor sweeps support "
            "thermo-axis grids (voltage/temperature/pressure/concentration with "
            "species or ratio axes) with residual-ranked neighbor propagation and "
            "bisection continuation."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="periodic lattice topologies",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "Rectangular, hexagonal, triangular, and explicit custom multi-site periodic "
            "lattices lower into the current runtime; custom cells declare their neighbor "
            "graph either by distance cutoff or by explicit cell-offset bonds "
            "(LatticeModelDef.explicit_neighbors); "
            "trajectory and canonical steady-state execution are supported."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="canonical steady state",
        contract_level="first_class",
        status="supported",
        note=(
            "SolveMode.KMC_STEADY_STATE uses typed online detection and production controls "
            "and returns mean coverages plus per-process production TOFs with seed provenance; "
            "ensemble statistics validated against the analytic Langmuir steady state and a "
            "single-system kmcos comparison (MyFirstDiffusion, not a general cross-code claim)."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="one-site / two-site events",
        contract_level="first_class",
        status="supported",
        note=(
            "One-site and two-site event patterns select and execute through the same "
            "rejection-free slot kernel, validated event-by-event against an independent "
            "reference kernel and a single-system kmcos comparison."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="direct time-acceleration helpers",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "AcceleratedKMC implements only the none and rate_rescaling strategies; "
            "superbasin and tau_leaping are reserved spellings with no implementation "
            "(an earlier prototype produced statistically wrong trajectories and was "
            "removed): selecting them raises ValueError at set_acceleration_strategy "
            "during configuration, and canonical compile/prepare/run fails closed for "
            "them. Helper availability alone does not imply canonical "
            "compile/prepare/run support or distribution-level correctness."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="canonical trajectory rate rescaling",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "SolverRequest.acceleration supports exact explicit-none trajectories "
            "(on python_baseline or numba) and bounded rate_rescaling through "
            "compile -> prepare_run -> run on python_baseline; the rate_rescaling "
            "path preserves the stationary distribution (ensemble steady-state "
            "statistics match the exact kernel within Monte Carlo error in the test "
            "suite). Canonical superbasin, "
            "tau_leaping, pattern-event, steady-state, and non-none numba "
            "acceleration combinations fail closed."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="optional numba acceleration path",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "EventDrivenKMC(backend='numba') runs an executable CPU Fenwick-tree "
            "slot kernel compiled with Numba @njit when numba is installed and an "
            "identical deterministic NumPy fallback otherwise (_numba_jitted matches "
            "NUMBA_AVAILABLE), supporting classic 1/2-site events, site-type "
            "constraints, pair interactions, process counts, snapshots, trajectories, "
            "and replica ensembles; multi-body clusters/patterns/hooks fall back per step "
            "to _event_rates. Replica batching utilities live under hetkin.lattice.replicas."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="pairwise lateral interactions",
        contract_level="experimental",
        status="partially supported",
        note="Runtime can consume pairwise interactions where defined in the mechanism.",
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="bounded cluster interactions",
        contract_level="experimental",
        status="supported but limited",
        note="Point terms plus nearest-neighbour pair and triplet cluster terms lower into the runtime; this is not a general cluster-expansion framework.",
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="coverage-targeted initial states",
        contract_level="experimental",
        status="supported",
        note=(
            "CoverageSeedSpec seeds random lattices matching target coverages "
            "(largest-remainder site counts), including denticity-consistent "
            "multidentate placement; seeded states are reproducible from the seed."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="restart chains and run budgets",
        contract_level="experimental",
        status="supported",
        note=(
            "KMCCheckpoint/KMCRunBudget persist lattice state to disk and bound runs "
            "by events/time/wall-clock with resume-from-path support; a resumed chain "
            "reproduces the uninterrupted run bit-for-bit (state, clock, and RNG key)."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="multi-scheme report scheduling",
        contract_level="experimental",
        status="supported",
        note=(
            "KMCEventRecorder implements event/elemevent/logtime report schemes with "
            "process and species filters, driven by run_with_reporting or "
            "run_temperature_program; the event-count and geometric-logtime cadence "
            "semantics are covered by deterministic tests. Not exposed through the "
            "CLI, and no byte-identity claim against historical reference artifacts."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="event history and site traces",
        contract_level="experimental",
        status="supported",
        note=(
            "run_with_history and record_site_trace record per-event histories and "
            "per-site occupancy traces; HDF5 preferred with JSONL fallback, and "
            "recorded histories round-trip through both formats."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="autocorrelation and MSD analysis",
        contract_level="first_class",
        status="supported",
        note=(
            "time_autocorrelation, mean_squared_displacement, and diffusion_coefficient "
            "analyze tracer diffusion from lattice trajectories; validated against the "
            "analytic diffusion coefficient D = r*a^2 of a rate-r hopping system and "
            "closed-form autocorrelations."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="hybrid KMC-ODE coupling",
        contract_level="not_public",
        status="supported but limited",
        note=(
            "run_hybrid (hetkin.lattice.hybrid) switches between KMC and mean-field ODE "
            "segments on timescale separation; the kmc_only and ode_only limits are "
            "validated (exact KMC parity and analytic Langmuir relaxation), but the "
            "adaptive interleaving is not statistically validated, the ODE phase fails "
            "closed for 3+ site patterns with site-type constraints, energy hooks, or "
            "state-dependent interactions, and the entry is not lowered through the "
            "canonical schema, so it is not part of the public contract."
        ),
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="canonical thermo compile",
        contract_level="experimental",
        status="not fully closed",
        note="Thermodynamic ingestion is narrower than a general lattice platform.",
    ),
    CapabilityEntry(
        family="lattice_kmc",
        capability="general cluster expansion",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "Point, pair, triplet, and general multi-body/long-range cluster figures "
            "with site-type variants lower into the runtime with lazy pattern matching "
            "and jit energy evaluation; the multi-body/long-range energy evaluation is "
            "validated against explicit geometric enumeration (no external parity). "
            "The full cluster-expansion surface expressed in "
            "arbitrary external potential forms (and graph semantics) remains outside the "
            "runtime contract."
        ),
    ),
    CapabilityEntry(
        family="electrochem",
        capability="reaction-level barrier shift",
        contract_level="experimental",
        status="supported",
        note=(
            "Mean-field electrochemical kinetics supporting CHE, non-PCET proton/electron "
            "decoupling, species and transition-state Stark shifts, Butler-Volmer, Marcus, "
            "and Marcus-Hush-Chidsey kinetics, ohmic iR drop, partial currents, Faradaic "
            "efficiencies, reaction/pH orders, and polarization DRC."
        ),
    ),
    CapabilityEntry(
        family="electrochem",
        capability="coupled 1D boundary layer",
        contract_level="experimental",
        status="supported",
        note=(
            "BoundaryLayer, CoupledBoundaryLayerModel, and PoissonNernstPlanckModel couple "
            "1D Nernst-Planck diffusion-migration, homogeneous bulk equilibria (with "
            "optional steric activity coupling and reaction-plane selectors), local pH, "
            "surface reconstruction, and surface kinetics across transient, steady-state, "
            "polarization sweeps, and StudyCompiler workflows."
        ),
    ),
    CapabilityEntry(
        family="electrochem",
        capability="1D steady-state GMPNP-Stern-Bikerman EDL and buffer microenvironment solver",
        contract_level="first_class",
        status="supported",
        note=(
            "1D steady-state generalized modified Poisson-Nernst-Planck with Stern Robin "
            "capacitance, Bikerman lattice-gas steric activity, smooth jamming saturation, "
            "and homogeneous carbonate/water mass action coupled on the same steric "
            "activities (zero-flux detailed balance; single-ion activity pH scale), "
            "certified against Gouy-Chapman and Bikerman-Grahame analytic limits, an "
            "independent SciPy finite-volume BVP in both formulations, second-order grid "
            "convergence in cell count and first-cell width, zero-current equilibrium "
            "invariants prod (gamma c)^nu = K_eq, the registered CatINT multi-observable "
            "gate (pH RMSE <= 0.20 at 0/1/10 nm, [K+] <= 0.03 M, log10[CO2] MAE <= 0.15), "
            "and implicit-function-theorem gradient checks near the packing limit."
        ),
    ),
    CapabilityEntry(
        family="electrochem",
        capability="self-consistent EDL-coupled electrokinetic steady-state solver",
        contract_level="first_class",
        status="supported",
        note=(
            "CoupledEDLMicrokineticModel solves surface microkinetics and the 1D "
            "GMPNP-Stern EDL self-consistently (flux-driven polarization sweeps, local "
            "activity-scale pH, Frumkin OHP drop, Stern-field dipole/polarizability "
            "shifts) and is certified through the registered CatINT Au(211) sweep "
            "(convergence, current growth, CO2 depletion) plus the shared analytic-limit, "
            "cross-solver, grid-convergence, invariant, and IFT/AD gates of the 1D EDL "
            "solver family."
        ),
    ),
    CapabilityEntry(
        family="electrochem",
        capability=(
            "multidimensional porous-electrode transport and transient capacitive EDL charging"
        ),
        contract_level="not_supported",
        status="not supported",
        note=(
            "Multidimensional (2D/3D) porous-electrode two-phase transport, gas-diffusion "
            "electrode multiphase cell models, and transient capacitive double-layer "
            "charging/impedance solvers are out of scope for this runtime."
        ),
    ),
    CapabilityEntry(
        family="thermo",
        capability="thermo registry import",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "Built-in Shomate/JANAF lookup plus user-supplied NASA-7 registry records "
            "with runtime source selection, fallback, and override files; no NASA-7 dataset "
            "is bundled, and this is not a general thermochemistry ingestion framework."
        ),
    ),
    CapabilityEntry(
        family="artifacts",
        capability="complete current-data visualization inventory",
        contract_level="first_class",
        status="supported",
        note=(
            "The explicit plot registry covers every public canonical result and typed "
            "analysis/data input currently exposed by HetKin, with theme-aware layout, "
            "visual QA, and deterministic report bundles. This 100% inventory boundary "
            "does not imply plots for physics or observables the runtime does not compute."
        ),
    ),
    CapabilityEntry(
        family="artifacts",
        capability="scientific report bundle",
        contract_level="first_class",
        status="supported",
        note=(
            "write_figure_report_bundle and write_canonical_report_bundle emit deterministic "
            "HTML/JSON manifests with checksums, MIME types, and explicit generated, "
            "not-requested, not-applicable, unsupported, or failed status semantics."
        ),
    ),
    CapabilityEntry(
        family="artifacts",
        capability="static figure bundle export",
        contract_level="first_class",
        status="supported",
        note=(
            "`write_execution_figures` and surface writers export `pdf`, `png`, `svg`, "
            "`jpg`, `jpeg`, `webp`, `tif`, and `tiff`."
        ),
    ),
    CapabilityEntry(
        family="artifacts",
        capability="built-in palettes and style presets",
        contract_level="first_class",
        status="supported",
        note=(
            "`FigureStyleSpec.nature(...)` (default) and `FigureStyleSpec.from_palette(...)` "
            "expose `nature`, `hetkin`, `colorblind`, `dark`, and `print` themes."
        ),
    ),
    CapabilityEntry(
        family="artifacts",
        capability="lattice animation export",
        contract_level="experimental",
        status="supported but limited",
        note=(
            "`animate_lattice_snapshots` supports `.gif`, `.mp4`, and `.webm`; "
            "snapshot export covers the supported lattice topology family through a plotting helper, not the canonical static artifact bundle."
        ),
    ),
    CapabilityEntry(
        family="artifacts",
        capability="mechanism digraph and LaTeX summary",
        contract_level="experimental",
        status="supported",
        note=(
            "build_mechanism_graph and write_mechanism_graph_artifact emit Graphviz "
            "DOT, and latex_model_summary emits a compilable LaTeX model summary; "
            "pure-text writers with no external graphviz/LaTeX requirement at build "
            "time, with graph structure and LaTeX escaping covered by deterministic "
            "tests."
        ),
    ),
    CapabilityEntry(
        family="analysis",
        capability="sensitivity and rate-control diagnostics",
        contract_level="first_class",
        status="supported",
        note=(
            "degree_rate_control, thermodynamic_degree_rate_control, "
            "reaction_diagnostics, fisher_information, and integrated-rate-control "
            "extrapolation probe step sensitivities and information content of "
            "mean-field solves."
        ),
    ),
    CapabilityEntry(
        family="analysis",
        capability="adsorption isotherms",
        contract_level="first_class",
        status="supported",
        note=(
            "kinetic_isotherm and thermodynamic_isotherm sweep pressure axes through "
            "compute_isotherm; both entries reproduce the closed-form single-adsorbate "
            "Langmuir isotherm and the closed-form two-adsorbate competition solution "
            "within solver tolerance."
        ),
    ),
    CapabilityEntry(
        family="analysis",
        capability="per-site-type turnover analysis",
        contract_level="experimental",
        status="supported",
        note=(
            "per_site_type_tof and count_events_by_site_type decompose lattice event "
            "histories by site type and coordination (Zacros/MonteCoffee convention); "
            "counts are validated by exact event-participation identities in the test "
            "suite."
        ),
    ),
    CapabilityEntry(
        family="inference",
        capability="MAP, Laplace, and MCMC inference",
        contract_level="first_class",
        status="supported",
        note=(
            "InferenceProblem couples a model, an observation operator, and one of the "
            "Gaussian, relative-Gaussian, Student-t, log-normal, Poisson, or calibrated "
            "likelihoods; supports thermodynamically consistent state-function slots "
            "(adsorbate_free_energy, ts_intrinsic_latent, symmetric_interaction) with "
            "ThermodynamicConsistencyError enforcement and smooth barrier-floor closure "
            "(barrier_floor_policy='smooth_thermo'), IFT adjoint gradients, and "
            "sample_posterior dispatching to HMC and NUTS samplers. Validated in the "
            "gradient audit and in tutorial 08."
        ),
    ),
    CapabilityEntry(
        family="design",
        capability="expected-information-gain design",
        contract_level="first_class",
        status="supported",
        note=(
            "design_next ranks candidate protocols by the stable D-optimal form of the "
            "expected information gain; the linear-Gaussian case is validated against "
            "the closed-form gain (analytic scalar result and design_next/linear-"
            "Gaussian equivalence) in the test suite."
        ),
    ),
)

CONTRACT_LEVELS: tuple[tuple[str, str], ...] = (
    ("first_class", "Supported first-class public contract."),
    ("experimental", "Public but intentionally bounded or incomplete contract."),
    ("deprecated", "Public surface scheduled for removal."),
    ("not_public", "Implemented or discussed internally but not part of the public contract."),
    ("not_supported", "Explicitly outside the supported runtime contract."),
)


KNOWN_GAPS: tuple[str, ...] = (
    "Lattice canonical thermo compile is narrower than a general energetics/geometry ingestion framework.",
    "Electrochemical support couples CHE/non-PCET/Stark/Butler-Volmer/Marcus/MHC barrier shifts, "
    "Randles RC iR/C_dl kinetics, and 1D Nernst-Planck boundary layers to mean-field kinetics; "
    "full multidimensional multiphase cell models remain outside scope.",
    "Visualization coverage is complete only for current canonical results and typed analysis/data inputs; HetKin does not invent uncomputed physics, missing observables, units, or uncertainty semantics merely to draw a chart.",
    "Scaling-relation and free-energy-diagram figures require explicit analysis payloads.",
    "Lattice KMC cluster expansion covers point, pair, triplet, and general multi-body/long-range figures with site-type variants, but the full cluster-expansion surface expressed in arbitrary external potential forms (and graph semantics) remains outside the runtime contract.",
    "Thermo registry runtime closure covers Shomate, JANAF, and user-supplied NASA-7 records "
    "with source selection, fallback, and override files, but it is not a general "
    "thermochemistry ingestion framework and ships no bundled NASA-7 dataset.",
    "The lattice numba backend runs JIT-compiled Fenwick kernels only when optional `numba` "
    "is installed (falling back cleanly to identical deterministic NumPy kernels otherwise) and "
    "does not accelerate multi-body clusters, graph patterns, or canonical rate-rescaling.",
    "HetKin mean-field numerics run in JAX float64 (x64); the default log-ratio solver "
    "(z_i = ln(theta_i / theta_*) with analytic vacancy reconstruction, four cold starts, "
    "inverse-temperature homotopy, and reachability masking) resolves trace vacancies down "
    "to ~1e-300 without 1 - sum(theta) cancellation, though extreme-stiffness mechanisms "
    "requiring beyond-float64 exponent range or non-smooth kinetics outside the smooth "
    "thermodynamic closure may still challenge convergence.",
    "BEEF-vdW ensemble uncertainty propagation is an experimental uncertainty pipeline "
    "into canonical formation-energy surfaces, not a full DFT-workflow replacement.",
    "The pure traced condition-batch kernel (when fallback_on_high_residual=False) carries no "
    "pseudo-transient seeding or ODE fallback; default fallback_on_high_residual=True recovers "
    "failed rows host-side via continuation seeding, _ode_steady_state_fallback, and Newton polish.",
    "An assembled reactor network couples its nodes by molar flows through reservoirs, "
    "fixed-rate mass-flow controllers, split or pressure-driven valves, and walls; it has no "
    "pressure controller, so no node is held at a fixed pressure by an outlet that follows a "
    "change in the moles of gas, and a node carries one site loading rather than one per site type.",
)


REPRODUCIBILITY_NOTES: tuple[str, ...] = (
    "Importing hetkin.schema is lightweight and does not import JAX or probe accelerators; "
    "JAX-backed execution defaults to float64 through JAX_ENABLE_X64 unless explicitly overridden.",
    "The installed CLI resolves explicit device/platform settings before importing JAX. "
    "Library imports do not launch nvidia-smi; callers may invoke runtime GPU selection explicitly.",
)


TERMINOLOGY_GLOSSARY: tuple[tuple[str, str], ...] = (
    (
        "canonical schema",
        "Normalized ProblemDefinition and output schema objects under hetkin.schema.",
    ),
    (
        "compiled problem",
        "Family-specific compile-layer bundle produced from a canonical ProblemDefinition.",
    ),
    (
        "prepared run",
        "Execution-layer envelope returned by prepare_run() and still awaiting execution.",
    ),
    (
        "execution result",
        "Execution-layer result object carrying observables, diagnostics, metadata, and status.",
    ),
    ("canonical outputs", "Schema output payloads created by the one-way ExecutionResult adapter."),
)


def build_capability_manifest() -> dict[str, Any]:
    """Return the machine-readable capability manifest for release-facing tooling."""

    return {
        "manifest_version": 1,
        "generated_from": "src/hetkin/core/capabilities.py",
        "contract_levels": [
            {"name": name, "definition": definition} for name, definition in CONTRACT_LEVELS
        ],
        "capabilities": [
            {
                "family": entry.family,
                "capability": entry.capability,
                "contract_level": entry.contract_level,
                "status": entry.status,
                "note": entry.note,
            }
            for entry in CAPABILITY_MATRIX
        ],
        "known_gaps": list(KNOWN_GAPS),
        "reproducibility_notes": list(REPRODUCIBILITY_NOTES),
        "terminology": [
            {"term": term, "definition": definition} for term, definition in TERMINOLOGY_GLOSSARY
        ],
    }


def write_capability_manifest(path: str | Path) -> Path:
    """Write the machine-readable capability manifest to JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(build_capability_manifest(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_path


__all__ = [
    "CAPABILITY_MATRIX",
    "CONTRACT_LEVELS",
    "KNOWN_GAPS",
    "REPRODUCIBILITY_NOTES",
    "TERMINOLOGY_GLOSSARY",
    "CapabilityEntry",
    "build_capability_manifest",
    "write_capability_manifest",
]
