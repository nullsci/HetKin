#!/usr/bin/env python3
"""
Description: Frozen release-facing benchmark and reference-status contracts.

This module keeps the maintained-example truth surface in one place so docs,
CLI output, and tests can share the same bounded wording. It is intentionally
narrow: it records what HetKin ships today and whether each example is only a
local demonstration, blocked, or backed by a stronger reference claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

ALLOWED_REFERENCE_STATUSES = frozenset(
    ("no-reference", "anchor-only", "parity-verified", "blocked")
)


@dataclass(frozen=True, slots=True)
class ReleaseBenchmarkEntry:
    """One maintained example or release-facing benchmark entry."""

    name: str
    family: str
    workflow: str
    runnable: bool
    importable: bool
    reference_status: str
    main_output: str
    command: str
    source_path: str
    generated_dir: str
    generated_outputs: tuple[str, ...]
    reference_manifest: str | None = None
    reference_artifact_path: str | None = None
    provenance_note: str | None = None
    reference_validation_command: str | None = None
    status_reason: str = ""
    metric_name: str | None = None
    metric_threshold: str | None = None
    observed_value: str | None = None

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        family = str(self.family).strip()
        workflow = str(self.workflow).strip()
        main_output = str(self.main_output).strip()
        command = str(self.command).strip()
        source_path = str(self.source_path).strip()
        generated_dir = str(self.generated_dir).strip()
        reference_manifest = (
            None if self.reference_manifest is None else str(self.reference_manifest).strip()
        )
        reference_artifact_path = (
            None
            if self.reference_artifact_path is None
            else str(self.reference_artifact_path).strip()
        )
        provenance_note = (
            None if self.provenance_note is None else str(self.provenance_note).strip()
        )
        reference_validation_command = (
            None
            if self.reference_validation_command is None
            else str(self.reference_validation_command).strip()
        )
        status_reason = str(self.status_reason).strip()
        if not name:
            raise ValueError("ReleaseBenchmarkEntry.name must be non-empty")
        if not family:
            raise ValueError("ReleaseBenchmarkEntry.family must be non-empty")
        if not workflow:
            raise ValueError("ReleaseBenchmarkEntry.workflow must be non-empty")
        if self.reference_status not in ALLOWED_REFERENCE_STATUSES:
            raise ValueError(
                "ReleaseBenchmarkEntry.reference_status must be one of "
                f"{sorted(ALLOWED_REFERENCE_STATUSES)}"
            )
        if not main_output:
            raise ValueError("ReleaseBenchmarkEntry.main_output must be non-empty")
        if not command:
            raise ValueError("ReleaseBenchmarkEntry.command must be non-empty")
        if not source_path:
            raise ValueError("ReleaseBenchmarkEntry.source_path must be non-empty")
        if not generated_dir:
            raise ValueError("ReleaseBenchmarkEntry.generated_dir must be non-empty")
        if (
            self.reference_status in {"anchor-only", "parity-verified", "blocked"}
            and not reference_manifest
        ):
            raise ValueError(
                "ReleaseBenchmarkEntry.reference_manifest is required when a reference status "
                "needs an explicit manifest"
            )
        if self.reference_status in {"anchor-only", "parity-verified"}:
            missing_evidence_fields = [
                field_name
                for field_name, value in (
                    ("reference_artifact_path", reference_artifact_path),
                    ("provenance_note", provenance_note),
                    ("reference_validation_command", reference_validation_command),
                )
                if not value
            ]
            if missing_evidence_fields:
                raise ValueError(
                    "ReleaseBenchmarkEntry anchor-only/parity-verified entries require "
                    f"{', '.join(missing_evidence_fields)}"
                )
        if self.reference_status == "parity-verified" and (
            not self.metric_name or not self.metric_threshold or self.observed_value is None
        ):
            raise ValueError(
                "ReleaseBenchmarkEntry parity-verified entries require metric_name, "
                "metric_threshold, and observed_value"
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "workflow", workflow)
        object.__setattr__(self, "main_output", main_output)
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "source_path", source_path)
        object.__setattr__(self, "generated_dir", generated_dir)
        object.__setattr__(
            self,
            "generated_outputs",
            tuple(str(path) for path in self.generated_outputs if str(path).strip()),
        )
        object.__setattr__(
            self,
            "reference_manifest",
            reference_manifest,
        )
        object.__setattr__(self, "reference_artifact_path", reference_artifact_path)
        object.__setattr__(self, "provenance_note", provenance_note)
        object.__setattr__(self, "reference_validation_command", reference_validation_command)
        object.__setattr__(self, "status_reason", status_reason)

    def to_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "workflow": self.workflow,
            "runnable": self.runnable,
            "importable": self.importable,
            "reference_status": self.reference_status,
            "main_output": self.main_output,
            "command": self.command,
            "source_path": self.source_path,
            "generated_dir": self.generated_dir,
            "generated_outputs": list(self.generated_outputs),
            "reference_manifest": self.reference_manifest,
            "reference_artifact_path": self.reference_artifact_path,
            "provenance_note": self.provenance_note,
            "reference_validation_command": self.reference_validation_command,
            "status_reason": self.status_reason,
            "metric_name": self.metric_name,
            "metric_threshold": self.metric_threshold,
            "observed_value": self.observed_value,
        }


RELEASE_BENCHMARKS: tuple[ReleaseBenchmarkEntry, ...] = (
    ReleaseBenchmarkEntry(
        name="Batch isothermal reactor profile (HetKin toy)",
        family="mean-field",
        workflow="HetKin-owned mean-field batch isothermal reactor-profile toy (H2 adsorption)",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/reactor_profile_batch/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/reactor_profile_batch.py",
        source_path="docs/_scripts/examples/reactor_profile_batch.py",
        generated_dir="docs/_generated/reactor_profile_batch",
        generated_outputs=(
            "docs/_generated/reactor_profile_batch/result.json",
            "docs/_generated/reactor_profile_batch/run_summary.json",
        ),
        status_reason=(
            "Local bounded HetKin batch reactor lane demonstration without an external "
            "reactor reference."
        ),
    ),
    ReleaseBenchmarkEntry(
        name="CSTR isothermal reactor profile (HetKin toy)",
        family="mean-field",
        workflow="HetKin-owned mean-field CSTR isothermal reactor-profile toy (H2 adsorption)",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/reactor_profile_cstr/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/reactor_profile_cstr.py",
        source_path="docs/_scripts/examples/reactor_profile_cstr.py",
        generated_dir="docs/_generated/reactor_profile_cstr",
        generated_outputs=(
            "docs/_generated/reactor_profile_cstr/result.json",
            "docs/_generated/reactor_profile_cstr/run_summary.json",
        ),
        status_reason="HetKin-owned CSTR lane demonstration without an external reactor reference.",
    ),
    ReleaseBenchmarkEntry(
        name="Electrochem HER polarization toy",
        family="electrochem",
        workflow="HetKin-owned mean-field polarization sweep with Tafel window (PCET stand-in)",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/polarization_her_toy/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/polarization_her_toy.py",
        source_path="docs/_scripts/examples/polarization_her_toy.py",
        generated_dir="docs/_generated/polarization_her_toy",
        generated_outputs=("docs/_generated/polarization_her_toy/result.json",),
        status_reason="Local electrochemistry polarization demonstration without external parity artifact.",
    ),
    ReleaseBenchmarkEntry(
        name="Mean-field Langmuir steady-state toy",
        family="mean-field",
        workflow="HetKin-owned minimal Langmuir adsorption steady-state run",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/meanfield_langmuir_steady/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/meanfield_langmuir_steady.py",
        source_path="docs/_scripts/examples/meanfield_langmuir_steady.py",
        generated_dir="docs/_generated/meanfield_langmuir_steady",
        generated_outputs=("docs/_generated/meanfield_langmuir_steady/result.json",),
        status_reason="Synthetic steady-state mean-field toy for release ledger coverage.",
    ),
    ReleaseBenchmarkEntry(
        name="Mean-field transient CO oxidation toy",
        family="mean-field",
        workflow="HetKin-owned minimal CO adsorption transient trajectory",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/meanfield_transient_co_toy/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/meanfield_transient_co_toy.py",
        source_path="docs/_scripts/examples/meanfield_transient_co_toy.py",
        generated_dir="docs/_generated/meanfield_transient_co_toy",
        generated_outputs=("docs/_generated/meanfield_transient_co_toy/result.json",),
        status_reason="Synthetic transient mean-field toy for ignition-style benchmarking.",
    ),
    ReleaseBenchmarkEntry(
        name="PFR isothermal reactor profile (HetKin toy)",
        family="mean-field",
        workflow="HetKin-owned mean-field PFR isothermal reactor-profile toy (H2 adsorption)",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/reactor_profile_pfr/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/reactor_profile_pfr.py",
        source_path="docs/_scripts/examples/reactor_profile_pfr.py",
        generated_dir="docs/_generated/reactor_profile_pfr",
        generated_outputs=(
            "docs/_generated/reactor_profile_pfr/result.json",
            "docs/_generated/reactor_profile_pfr/run_summary.json",
        ),
        status_reason="HetKin-owned PFR lane demonstration without an external reactor reference.",
    ),
    ReleaseBenchmarkEntry(
        name="Reactor TPD surface ramp (HetKin toy)",
        family="mean-field",
        workflow="HetKin-owned batch temperature-programmed desorption ramp",
        runnable=True,
        importable=False,
        reference_status="no-reference",
        main_output="docs/_generated/reactor_profile_tpd/result.json",
        command="HETKIN_JAX_PLATFORM=cpu python docs/_scripts/examples/reactor_profile_tpd.py",
        source_path="docs/_scripts/examples/reactor_profile_tpd.py",
        generated_dir="docs/_generated/reactor_profile_tpd",
        generated_outputs=("docs/_generated/reactor_profile_tpd/result.json",),
        status_reason="Local TPD-style ramp without external TPD reference artifact.",
    ),
    ReleaseBenchmarkEntry(
        name="Cantera ptcombust.yaml Pt surface kinetics parity",
        family="mean-field",
        workflow="External simulator forward-rate parity (ptcombust.yaml, 800 K, 1 bar)",
        runnable=True,
        importable=False,
        reference_status="parity-verified",
        main_output="tests/fixtures/benchmarks/cantera_ptcombust_interface/manifest.json",
        command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case cantera --skip-upstream"
        ),
        source_path="tools/validate_external_parity.py",
        generated_dir="tests/fixtures/benchmarks/cantera_ptcombust_interface",
        generated_outputs=(
            "tests/fixtures/benchmarks/cantera_ptcombust_interface/manifest.json",
            "tests/fixtures/benchmarks/cantera_ptcombust_interface/reference_cantera.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/cantera_ptcombust_interface/manifest.json",
        reference_artifact_path=(
            "tests/fixtures/benchmarks/cantera_ptcombust_interface/reference_cantera.json"
        ),
        provenance_note=(
            "Live Cantera 3.2.0 built-in ptcombust.yaml (gas + Pt_surf, 800 K, 1 bar). All 24 "
            "interface reactions are registered: the explicit kinetic orders (R0/R14/R18) are "
            "reproduced via the forward_orders field, the six endergonic irreversible steps "
            "[0, 7, 18, 19, 20, 23] are evaluated without an endergonic barrier floor "
            "(barrier_floor_policy=none), and a trace-radical feed vector (H/O/OH at 1e-6) "
            "makes the three radical sticking steps R2/R6/R9 active, so every reaction "
            "enters the criterion (max abs log10 ratio 7.504e-11 over 91 active "
            "reaction-vector pairs across 7 coverage vectors)."
        ),
        reference_validation_command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case cantera --skip-upstream"
        ),
        status_reason=(
            "Parity verified across all 24 interface reactions (median abs log10 ratio "
            "1.591e-15; max abs log10 ratio 7.504e-11); no reactions are excluded."
        ),
        metric_name="max_abs_log10_ratio_stoichiometric",
        metric_threshold="<= 1.0e-4",
        observed_value=("5.429e-06 (median_all_active=1.696e-13; n_stoichiometric=14/21)"),
    ),
    ReleaseBenchmarkEntry(
        name="PyMKM HER steady-state polarization parity",
        family="electrochem",
        workflow="External simulator electrochemical PCET parity (T=298 K, pH=0)",
        runnable=True,
        importable=False,
        reference_status="parity-verified",
        main_output="tests/fixtures/benchmarks/pymkm_her_polarization/manifest.json",
        command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case pymkm --skip-upstream"
        ),
        source_path="tools/validate_external_parity.py",
        generated_dir="tests/fixtures/benchmarks/pymkm_her_polarization",
        generated_outputs=(
            "tests/fixtures/benchmarks/pymkm_her_polarization/manifest.json",
            "tests/fixtures/benchmarks/pymkm_her_polarization/reference_pymkm.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/pymkm_her_polarization/manifest.json",
        reference_artifact_path=(
            "tests/fixtures/benchmarks/pymkm_her_polarization/reference_pymkm.json"
        ),
        provenance_note=(
            "Live PyMKM electroMKM examples/HER reference run across U=[-0.3, -0.2, -0.1, "
            "0.0, 0.05, 0.1] V vs SHE at T=298 K, pH=0, P=1 bar."
        ),
        reference_validation_command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case pymkm --skip-upstream"
        ),
        status_reason=(
            "Parity verified against PyMKM electroMKM steady-state H* coverages and HER "
            "turnover rates across all 6 potentials."
        ),
        metric_name="max_theta_abs_diff; max_abs_log10_rate_ratio",
        metric_threshold="max_theta_abs_diff <= 1.0e-4; max_abs_log10_rate_ratio <= 1.0e-3",
        observed_value="max_theta_abs_diff=1.422e-06; max_abs_log10_rate_ratio=7.671e-05",
    ),
    ReleaseBenchmarkEntry(
        name="kmcos MyFirstDiffusion explicit-neighbor KMC parity",
        family="lattice",
        workflow="External KMC explicit-neighbor 16x16 simple-cubic ensemble parity",
        runnable=True,
        importable=False,
        reference_status="parity-verified",
        main_output="tests/fixtures/benchmarks/kmcos_myfirstdiffusion/manifest.json",
        command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case kmcos --skip-upstream"
        ),
        source_path="tools/validate_external_parity.py",
        generated_dir="tests/fixtures/benchmarks/kmcos_myfirstdiffusion",
        generated_outputs=(
            "tests/fixtures/benchmarks/kmcos_myfirstdiffusion/manifest.json",
            "tests/fixtures/benchmarks/kmcos_myfirstdiffusion/reference_kmcos.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/kmcos_myfirstdiffusion/manifest.json",
        reference_artifact_path=(
            "tests/fixtures/benchmarks/kmcos_myfirstdiffusion/reference_kmcos.json"
        ),
        provenance_note=(
            "Live kmcos Fortran local_smart MyFirstDiffusion (16x16 lattice, T=600 K, "
            "p_CO=0.2 bar, dG=-0.5 eV, 3-seed stationary ensemble)."
        ),
        reference_validation_command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case kmcos --skip-upstream"
        ),
        status_reason=(
            "Parity verified against kmcos base process rates and 3-seed sublattice/total CO "
            "coverages."
        ),
        metric_name="max_base_rate_rel_error; total_co_coverage_abs_diff",
        metric_threshold="max_base_rate_rel_error <= 1.0e-4; total_co_coverage_abs_diff <= 0.03",
        observed_value=(
            "max_base_rate_rel_error=1.901e-06; total_co_coverage_abs_diff=6.510e-04 "
            "(max_sublattice_abs_diff=1.432e-03)"
        ),
    ),
    ReleaseBenchmarkEntry(
        name="CatMAP CO oxidation descriptor-sweep parity",
        family="mean-field",
        workflow="External descriptor-mapped Shomate microkinetic parity (500 K)",
        runnable=True,
        importable=False,
        reference_status="parity-verified",
        main_output="tests/fixtures/benchmarks/catmap_co_oxidation/manifest.json",
        command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case catmap --skip-upstream"
        ),
        source_path="tools/validate_external_parity.py",
        generated_dir="tests/fixtures/benchmarks/catmap_co_oxidation",
        generated_outputs=(
            "tests/fixtures/benchmarks/catmap_co_oxidation/manifest.json",
            "tests/fixtures/benchmarks/catmap_co_oxidation/reference_catmap.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/catmap_co_oxidation/manifest.json",
        reference_artifact_path=(
            "tests/fixtures/benchmarks/catmap_co_oxidation/reference_catmap.json"
        ),
        provenance_note=(
            "Live CatMAP CO_oxidation.mkm tutorial across 5 (E_O, E_CO) descriptors at T=500 K "
            "aligned to common Shomate enthalpy reference."
        ),
        reference_validation_command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_external_parity.py "
            "--case catmap --skip-upstream"
        ),
        status_reason=(
            "Parity verified across all 5 (E_O, E_CO) descriptor points for coverages and "
            "forward Arrhenius rate constants."
        ),
        metric_name="max_coverage_rel_err; max_abs_log10_tof_ratio; max_kf_abs_log10_ratio",
        metric_threshold=(
            "max_coverage_rel_err <= 1.0e-2; max_abs_log10_tof_ratio <= 1.0e-2; "
            "max_kf_abs_log10_ratio <= 1.0e-2"
        ),
        observed_value=(
            "max_coverage_rel_err=1.602e-03; max_abs_log10_tof_ratio=6.898e-04; "
            "max_kf_abs_log10_ratio=3.393e-04 (5 descriptors, 3 resolved, 2 converged)"
        ),
    ),
    ReleaseBenchmarkEntry(
        name="CatINT 0.1 M KHCO3 CO2RR EDL and GMPNP parity",
        family="electrochem",
        workflow=(
            "Activity-coupled CatINT EDL parity (registered default), SciPy solve_bvp "
            "cross-check, coupled solve, single-factor ablation"
        ),
        runnable=True,
        importable=False,
        reference_status="parity-verified",
        main_output="tests/fixtures/benchmarks/catint_khco3_co2rr/manifest.json",
        command="HETKIN_JAX_PLATFORM=cpu python tools/validate_catint_co2rr.py",
        source_path="tools/validate_catint_co2rr.py",
        generated_dir="tests/fixtures/benchmarks/catint_khco3_co2rr",
        generated_outputs=(
            "tests/fixtures/benchmarks/catint_khco3_co2rr/manifest.json",
            "tests/fixtures/benchmarks/catint_khco3_co2rr/reference_catint.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/catint_khco3_co2rr/manifest.json",
        reference_artifact_path="tests/fixtures/benchmarks/catint_khco3_co2rr/reference_catint.json",
        provenance_note=(
            "Ringe et al., Nat. Commun. 11, 33 (2020), DOI: 10.1038/s41467-019-13777-z "
            "(CatINT 0.1 M KHCO3 CO2RR, -0.6..-1.1 V vs SHE) with activity-coupled equilibria "
            "(gamma_steric in homogeneous mass action, single-ion activity pH scale), x=0+ "
            "boundary-extrapolated observables, independent SciPy solve_bvp cross-check in both "
            "formulations, CoupledEDLMicrokineticModel self-consistent sweep, and single-factor "
            "ablation (paper/scripts/catint_ablation.py)."
        ),
        reference_validation_command="HETKIN_JAX_PLATFORM=cpu python tools/validate_catint_co2rr.py",
        status_reason=(
            "Parity verified with the thermodynamically consistent activity-coupled default on "
            "Stern-plane (0 nm), 1 nm, and 10 nm pH, RP K+, RP CO2, SciPy solve_bvp (both "
            "formulations), and self-consistent EDL coupling; the historical "
            "concentration-equilibrium formulation (0.5517 pH RMSE, zero-flux detailed-balance "
            "violation) is documented as ablation A1, not a registered pass item."
        ),
        metric_name=(
            "rmse_ph_rp_0nm; rmse_ph_1nm; rmse_ph_enp_10nm; rmse_k_plus_rp_M; "
            "mae_log10_co2_rp; scipy_max_ph_diff"
        ),
        metric_threshold=(
            "rmse_ph_rp_0nm<=0.20; rmse_ph_1nm<=0.20; rmse_ph_enp_10nm<=0.20; "
            "rmse_k_plus_rp_M<=0.03; mae_log10_co2_rp<=0.15; scipy_max_ph_diff<=1e-6"
        ),
        observed_value=(
            "rmse_ph_rp_0nm=0.1477; rmse_ph_1nm=0.1106; rmse_ph_enp_10nm=0.0915; "
            "rmse_k_plus_rp_M=0.0202 M; mae_log10_co2_rp=0.0948; scipy_max_ph_diff=2.272e-09 "
            "(x=0+ boundary-extrapolated: pH 0.1327, K+ 6.8e-04 M, log10 CO2 0.0581; "
            "legacy uncoupled 0.5517 retained as ablation A1 only)"
        ),
    ),
    ReleaseBenchmarkEntry(
        name="1D PDE spatial grid-refinement convergence (Washcoat, PNP, PFR)",
        family="electrochem",
        workflow="5-level mesh refinement O(h^2) convergence proof against analytical PDEs",
        runnable=True,
        importable=False,
        reference_status="parity-verified",
        main_output="tests/fixtures/benchmarks/1d_grid_convergence/manifest.json",
        command="HETKIN_JAX_PLATFORM=cpu python tools/validate_1d_grid_convergence.py",
        source_path="tools/validate_1d_grid_convergence.py",
        generated_dir="tests/fixtures/benchmarks/1d_grid_convergence",
        generated_outputs=(
            "tests/fixtures/benchmarks/1d_grid_convergence/manifest.json",
            "tests/fixtures/benchmarks/1d_grid_convergence/reference_convergence.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/1d_grid_convergence/manifest.json",
        reference_artifact_path=(
            "tests/fixtures/benchmarks/1d_grid_convergence/reference_convergence.json"
        ),
        provenance_note=(
            "Closed-form analytical solutions for PorousWashcoat1D slab Thiele modulus, "
            "Gouy-Chapman-Stern Poisson-Nernst-Planck 1:1 EDL, and Danckwerts axial-dispersion PFR."
        ),
        reference_validation_command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_1d_grid_convergence.py"
        ),
        status_reason=(
            "Second-order O(h^2) spatial discretization order verified across all three 1D PDE "
            "solvers against exact analytical solutions."
        ),
        metric_name="min_l2_convergence_order",
        metric_threshold=">= 1.90 across all 3 1D PDE solvers",
        observed_value=(
            "washcoat_order=1.9960; pnp_gcs_order=1.9575; pfr_order=1.9982 "
            "(finest_L2 <= 2.316e-05)"
        ),
    ),
    ReleaseBenchmarkEntry(
        name="Out-of-sample CO2RR experimental validation (Wang et al. 2023 Fe-poN-C/Fe)",
        family="electrochem",
        workflow="Fit-then-predict out-of-sample CO2RR polarization validation",
        runnable=True,
        importable=False,
        reference_status="anchor-only",
        main_output="tests/fixtures/benchmarks/literature_fen4_co2rr/manifest.json",
        command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_literature_oos.py "
            "--catalyst Fe-poN-C/Fe"
        ),
        source_path="tools/validate_literature_oos.py",
        generated_dir="tests/fixtures/benchmarks/literature_fen4_co2rr",
        generated_outputs=(
            "tests/fixtures/benchmarks/literature_fen4_co2rr/manifest.json",
            "tests/fixtures/benchmarks/literature_fen4_co2rr/source_data.json",
        ),
        reference_manifest="tests/fixtures/benchmarks/literature_fen4_co2rr/manifest.json",
        reference_artifact_path="tests/fixtures/benchmarks/literature_fen4_co2rr/source_data.json",
        provenance_note=(
            "Wang et al., Nat. Commun. 14, 5108 (2023), DOI: 10.1038/s41467-023-40667-2 "
            "Fe-poN-C/Fe CO2RR Source Data: 4 intrinsic kinetic parameters fitted ONLY on "
            "[-0.25..-0.55] V vs RHE at canonical 60 um BL predict unseen [-0.65..-0.75] V vs RHE."
        ),
        reference_validation_command=(
            "HETKIN_JAX_PLATFORM=cpu python tools/validate_literature_oos.py "
            "--catalyst Fe-poN-C/Fe"
        ),
        status_reason=(
            "Experimental anchor-only out-of-sample validation: 4 kinetic parameters fitted on low "
            "overpotential predict unseen mass-transport-limited CO2 depletion regime."
        ),
        metric_name=(
            "held_out_test_j_co_rmse_ma_cm2; held_out_test_j_co_mape_pct; "
            "held_out_test_fe_co_mae_pct"
        ),
        metric_threshold="j_CO_RMSE <= 3.0 mA/cm2; j_CO_MAPE <= 20.0%; FE_CO_MAE <= 8.0%",
        observed_value=("j_CO_RMSE=2.381 mA/cm2; j_CO_MAPE=13.48%; FE_CO_MAE=4.61% (nfev=11)"),
    ),
)


def build_release_benchmark_manifest() -> dict[str, Any]:
    """Return the frozen machine-readable release benchmark manifest."""

    ordered_entries = sorted(RELEASE_BENCHMARKS, key=lambda entry: entry.name.lower())
    by_status = {
        status: sum(1 for entry in ordered_entries if entry.reference_status == status)
        for status in sorted(ALLOWED_REFERENCE_STATUSES)
    }
    return {
        "manifest_version": 1,
        "entries": [entry.to_payload() for entry in ordered_entries],
        "summary": {
            "total_examples": len(ordered_entries),
            "runnable_examples": sum(1 for entry in ordered_entries if entry.runnable),
            "importable_examples": sum(1 for entry in ordered_entries if entry.importable),
            "by_reference_status": by_status,
        },
    }


def write_release_benchmark_manifest(path: str | Path) -> Path:
    """Write the release benchmark manifest JSON to a target path."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_release_benchmark_manifest()
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


__all__ = [
    "ALLOWED_REFERENCE_STATUSES",
    "RELEASE_BENCHMARKS",
    "ReleaseBenchmarkEntry",
    "build_release_benchmark_manifest",
    "write_release_benchmark_manifest",
]
