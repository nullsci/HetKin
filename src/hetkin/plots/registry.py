#!/usr/bin/env python3
"""Public plot catalog for discoverability and coverage auditing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlotSpec:
    name: str
    category: str
    required_data: str
    stability: str
    description: str
    alias_of: str | None = None


_PLOT_SPECS = (
    PlotSpec(
        "plot_parity",
        "validation",
        "paired reference/prediction values",
        "stable",
        "Identity parity and error statistics.",
    ),
    PlotSpec(
        "plot_residuals",
        "validation",
        "paired values and optional condition",
        "stable",
        "Residual versus sample or condition.",
    ),
    PlotSpec(
        "plot_solver_convergence_summary",
        "diagnostics",
        "final residual/iteration results",
        "stable",
        "Final solver convergence summary.",
    ),
    PlotSpec(
        "plot_balance_errors",
        "validation",
        "precomputed conservation errors",
        "stable",
        "Mass/element/site/energy closure errors.",
    ),
    PlotSpec(
        "plot_sweep_status_maps",
        "sweep",
        "SweepResult plus optional retained diagnostics",
        "stable",
        "Convergence, iteration, wall-time, residual maps.",
    ),
    PlotSpec(
        "plot_sweep_failure_summary",
        "sweep",
        "SweepResult",
        "stable",
        "Sweep failure reason totals.",
    ),
    PlotSpec(
        "plot_ensemble_confidence_band",
        "uncertainty",
        "aligned ensemble members",
        "stable",
        "Mean with a central ensemble-member interval or an explicitly selected bootstrap-mean interval.",
    ),
    PlotSpec(
        "plot_ensemble_distribution",
        "uncertainty",
        "ensemble member values",
        "stable",
        "Violin/box distributions.",
    ),
    PlotSpec(
        "plot_uncertainty_surface",
        "uncertainty",
        "2D uncertainty grid",
        "stable",
        "Descriptor uncertainty heatmap.",
    ),
    PlotSpec(
        "plot_lattice_snapshot",
        "kmc-spatial",
        "occupancy snapshot and code mapping",
        "stable",
        "Static lattice occupancy.",
    ),
    PlotSpec(
        "plot_lattice_snapshot_grid",
        "kmc-spatial",
        "multiple occupancy snapshots",
        "stable",
        "Snapshot small multiples.",
    ),
    PlotSpec(
        "plot_site_activity_map",
        "kmc-spatial",
        "precomputed per-site activity",
        "stable",
        "Spatial event activity.",
    ),
    PlotSpec(
        "plot_kmc_block_convergence",
        "kmc",
        "block means and optional CI",
        "stable",
        "Block convergence.",
    ),
    PlotSpec(
        "plot_replica_distribution",
        "kmc",
        "replica scalar values",
        "stable",
        "Across-seed distribution.",
    ),
    PlotSpec(
        "plot_reactor_performance",
        "reactor",
        "explicit conversion/selectivity/yield series",
        "stable",
        "Reactor performance from declared basis.",
    ),
    PlotSpec(
        "plot_reactor_flow_sankey",
        "reactor",
        "inlet/outlet species flows",
        "stable",
        "Species-flow Sankey.",
    ),
    PlotSpec(
        "plot_reactor_mass_transfer_profile",
        "reactor",
        "MassTransferReactorProfile, AxialDispersionProfile, or MultiscaleReactorProfile",
        "stable",
        "Bulk/surface gas pressures and transport diagnostics along reactor axis.",
    ),
    PlotSpec(
        "plot_washcoat_effectiveness",
        "reactor",
        "WashcoatPelletProfile",
        "stable",
        "Radial intra-particle gas pressure and coverage profiles with effectiveness.",
    ),
    PlotSpec(
        "plot_boundary_layer_profile",
        "electrochem",
        "BoundaryLayerSolution, BoundaryLayerSteadySolution, or CoupledBoundaryLayerSolution",
        "stable",
        "1D electrolyte boundary-layer concentration profiles and surface transients.",
    ),
    PlotSpec(
        "plot_coupled_polarization",
        "electrochem",
        "CoupledPolarizationResult",
        "stable",
        "Transport-coupled polarization curves, limiting current, and interfacial concentrations.",
    ),
    PlotSpec(
        "plot_current_decomposition",
        "electrochem",
        "step rates, electron counts, site density",
        "experimental",
        "Elementary-step current contributions.",
    ),
    PlotSpec(
        "plot_faradaic_efficiency",
        "electrochem",
        "product partial currents",
        "experimental",
        "Product Faradaic efficiency.",
    ),
    PlotSpec(
        "plot_tafel_diagnostics",
        "electrochem",
        "polarization data and fit slope",
        "experimental",
        "Tafel fit and residuals.",
    ),
    PlotSpec(
        "plot_edl_profile",
        "electrochem",
        "1D GMPNP EDL solution or MicroenvironmentResult",
        "experimental",
        "NM-to-um EDL potential, ionic/steric packing, and local pH profiles.",
    ),
    PlotSpec(
        "plot_apparent_reaction_orders",
        "electrochem",
        "PolarizationResult with reaction_orders or ph_reaction_order",
        "experimental",
        "Potential-dependent apparent gas and pH reaction orders.",
    ),
    PlotSpec(
        "plot_polarization_drc",
        "electrochem",
        "PolarizationResult with potential-dependent drc",
        "experimental",
        "Potential-dependent Campbell Degree of Rate Control curves.",
    ),
    PlotSpec(
        "plot_thermochemistry_curves",
        "thermo",
        "explicit Cp/H/S/G arrays",
        "stable",
        "Thermochemistry versus temperature.",
    ),
    PlotSpec(
        "plot_thermo_fit_residuals",
        "thermo",
        "fit residual arrays",
        "stable",
        "Fit residual and segment boundaries.",
    ),
    PlotSpec(
        "plot_thermo_segment_continuity",
        "thermo",
        "boundary jumps",
        "stable",
        "Piecewise thermo continuity.",
    ),
    PlotSpec(
        "plot_reaction_rate_decomposition",
        "analysis",
        "ReactionDiagnostics",
        "stable",
        "Forward/reverse/net rate decomposition.",
    ),
    PlotSpec(
        "plot_rate_constant_diagnostics",
        "analysis",
        "ReactionDiagnostics",
        "stable",
        "kf/kr/Kc diagnostics.",
    ),
    PlotSpec(
        "plot_partial_equilibrium_indices",
        "analysis",
        "ReactionDiagnostics",
        "stable",
        "Partial-equilibrium indices.",
    ),
    PlotSpec(
        "plot_reaction_thermodynamics_panel",
        "analysis",
        "ReactionDiagnostics",
        "stable",
        "Delta H, T Delta S, Delta G.",
    ),
    PlotSpec(
        "plot_consistency_report",
        "analysis",
        "ConsistencyReport",
        "stable",
        "Cycle and detailed-balance violations.",
    ),
)

_EXPLICIT_PUBLIC_PLOT_SPECS = (
    PlotSpec(
        "plot_activity_volcano",
        "sweep",
        "tof_surface, sabatier, contour_levels",
        "stable",
        "Publication-quality volcano plot with Sabatier analysis overlay.",
    ),
    PlotSpec(
        "plot_arrhenius",
        "thermo",
        "temperatures, rates, ea_app_eV",
        "stable",
        "Plot ln(r) vs 1/T and overlay a line with slope ``-Ea_app/k``.",
    ),
    PlotSpec(
        "plot_arrhenius_residuals",
        "thermo",
        "temperatures, rates, filepath",
        "stable",
        "Arrhenius linear fit and residuals, filtering invalid non-positive rates.",
    ),
    PlotSpec(
        "plot_autocorrelation",
        "analysis",
        "acf, lags, filepath",
        "stable",
        "Autocorrelation versus lag, one line per signal.",
    ),
    PlotSpec(
        "plot_balance_parity",
        "validation",
        "lhs, rhs, tolerance",
        "stable",
        "Parity view for inlet/outlet, production/consumption, or any balance sides.",
    ),
    PlotSpec(
        "plot_coverage_manifest",
        "analysis",
        "no additional data; returns the registry grouped by category",
        "stable",
        "Machine-readable chart names grouped by scientific category.",
    ),
    PlotSpec(
        "plot_coverage_map",
        "sweep",
        "result, species, vmin",
        "stable",
        "Plot a 2D coverage map over descriptor space.",
    ),
    PlotSpec(
        "plot_cstr_dynamics",
        "analysis",
        "profile, species, filepath",
        "stable",
        "Coverage time series of a CSTR/batch profile (coordinate = time).",
    ),
    PlotSpec(
        "plot_cumulative_event_counts",
        "kmc",
        "times, event_counts, filepath",
        "stable",
        "Cumulative mechanism event counts versus physical time.",
    ),
    PlotSpec(
        "plot_descriptor_points",
        "analysis",
        "ax, points, marker",
        "stable",
        "Overlay real DFT surface points onto an existing axes.",
    ),
    PlotSpec(
        "plot_diffusion_arrhenius",
        "thermo",
        "temperatures, diffusion_coefficients, filepath",
        "stable",
        "Arrhenius plot of tracer diffusion coefficients.",
    ),
    PlotSpec(
        "plot_drc_bars",
        "analysis",
        "drc, title, threshold",
        "stable",
        "Bar chart of Campbell's X_RC per elementary step.",
    ),
    PlotSpec(
        "plot_drc_map",
        "sweep",
        "result, step, vmin",
        "stable",
        "Plot a 2D degree-of-rate-control (DRC) map over descriptor space.",
    ),
    PlotSpec(
        "plot_dsc_bars",
        "analysis",
        "dsc, title, threshold",
        "stable",
        "Bar chart of degree-of-selectivity-control values.",
    ),
    PlotSpec(
        "plot_element_balance_errors",
        "validation",
        "precomputed element-balance error series; alias of plot_balance_errors",
        "stable",
        "Element-balance closure errors versus sample or condition.",
        alias_of="plot_balance_errors",
    ),
    PlotSpec(
        "plot_energy_balance_errors",
        "validation",
        "precomputed energy-balance error series; alias of plot_balance_errors",
        "stable",
        "Energy-balance closure errors versus sample or condition.",
        alias_of="plot_balance_errors",
    ),
    PlotSpec(
        "plot_ensemble_parity",
        "uncertainty",
        "reference, members, labels",
        "stable",
        "Parity of reference values against ensemble means.",
    ),
    PlotSpec(
        "plot_event_histogram",
        "kmc",
        "history, filepath",
        "stable",
        "Horizontal bar chart of event counts per mechanism step.",
    ),
    PlotSpec(
        "plot_fisher_information",
        "analysis",
        "fim, filepath",
        "stable",
        "Heatmap of the Fisher information matrix over reactions.",
    ),
    PlotSpec(
        "plot_fisher_information_ranking",
        "analysis",
        "fim, filepath",
        "stable",
        "Descending Fisher diagonal ranking complementary to the matrix heatmap.",
    ),
    PlotSpec(
        "plot_flux_balance",
        "validation",
        "result, filepath",
        "stable",
        "Species production/consumption and reaction reversibility summary.",
    ),
    PlotSpec(
        "plot_flux_diagram",
        "analysis",
        "model, flux, filepath",
        "stable",
        "Plot reaction network with edge widths proportional to net flux.",
    ),
    PlotSpec(
        "plot_free_energy_diagram",
        "thermo",
        "diagram, filepath, title",
        "stable",
        "Plot a free energy diagram with horizontal state lines and TS arcs.",
    ),
    PlotSpec(
        "plot_free_energy_ladder",
        "thermo",
        "reactions, temperature, potential",
        "stable",
        "Step diagram of ``G_IS → G_TS → G_FS`` for a sequence of elementary steps.",
    ),
    PlotSpec(
        "plot_isotherm",
        "analysis",
        "result, filepath",
        "stable",
        "Coverage-versus-pressure with optional convergence and residual diagnostics.",
    ),
    PlotSpec(
        "plot_isotope_switch",
        "analysis",
        "profile, species, filepath",
        "stable",
        "Label-fraction transients of an SSITKA switch experiment.",
    ),
    PlotSpec(
        "plot_kmc_steady_state_summary",
        "kmc",
        "result, filepath",
        "stable",
        "Mean coverages, process TOFs, event counts, and durations on separate axes.",
    ),
    PlotSpec(
        "plot_mass_balance_errors",
        "validation",
        "precomputed mass-balance error series; alias of plot_balance_errors",
        "stable",
        "Mass-balance closure errors versus sample or condition.",
        alias_of="plot_balance_errors",
    ),
    PlotSpec(
        "plot_msd",
        "analysis",
        "msd, lags, filepath",
        "stable",
        "Mean-squared displacement versus lag, one line per tracer.",
    ),
    PlotSpec(
        "plot_occupancy_timeseries",
        "kmc",
        "trajectory, species, filepath",
        "stable",
        "Occupancy (coverage) time series from a recorded KMC trajectory.",
    ),
    PlotSpec(
        "plot_polarization",
        "electrochem",
        "result, log_scale, filepath",
        "stable",
        "Plot :math:`|j|` (or j) vs. potential.",
    ),
    PlotSpec(
        "plot_reaction_energetics_bars",
        "analysis",
        "diagnostics, filepath",
        "stable",
        "Grouped bar chart of reaction enthalpy and free-energy change per step.",
    ),
    PlotSpec(
        "plot_reaction_network",
        "analysis",
        "network, node_sizes, edge_weights",
        "stable",
        "Render species/reaction connectivity with curved, offset multiedges.",
    ),
    PlotSpec(
        "plot_reaction_order_bars",
        "analysis",
        "orders, title, filepath",
        "stable",
        "Bar chart of apparent reaction orders per gas species.",
    ),
    PlotSpec(
        "plot_reactor_network_topology",
        "reactor",
        "network_def, solution, filepath",
        "stable",
        "Draw the reactor network as a directed node/device diagram.",
    ),
    PlotSpec(
        "plot_reactor_profile_panel",
        "reactor",
        "profile, filepath",
        "stable",
        "Adaptive profile panel with no empty or dropped optional observable.",
    ),
    PlotSpec(
        "plot_replica_spatial_statistics",
        "analysis",
        "states, occupied_codes, grid_shape",
        "stable",
        "Final occupancy probability and cross-replica standard deviation.",
    ),
    PlotSpec(
        "plot_scaling_error_histogram",
        "analysis",
        "residuals, data, bins",
        "stable",
        "Histogram of all scaling-relation residuals across adsorbates.",
    ),
    PlotSpec(
        "plot_scaling_relations",
        "analysis",
        "results, data, surface_names",
        "stable",
        "CatMAP-style scaling-relation figure: one subplot per adsorbate.",
    ),
    PlotSpec(
        "plot_selectivity_volcano",
        "sweep",
        "selectivity_surface, reference_materials, ax",
        "stable",
        "Selectivity volcano plot (0-1 scale).",
    ),
    PlotSpec(
        "plot_sensitivity_profile",
        "analysis",
        "profile, sensitivity, coordinate_name",
        "stable",
        "Per-step sensitivity traces along a reactor profile.",
    ),
    PlotSpec(
        "plot_site_balance_errors",
        "validation",
        "precomputed site-balance error series; alias of plot_balance_errors",
        "stable",
        "Site-balance closure errors versus sample or condition.",
        alias_of="plot_balance_errors",
    ),
    PlotSpec(
        "plot_site_occupancy_raster",
        "kmc",
        "trace, filepath",
        "stable",
        "Time×site occupancy raster for a SiteResolvedTrace-like object.",
    ),
    PlotSpec(
        "plot_site_type_tof",
        "analysis",
        "kmc, history, time_span",
        "stable",
        "Grouped bar chart of per-site-type TOF with event-count labels.",
    ),
    PlotSpec(
        "plot_solver_convergence_history",
        "analysis",
        "residual_norms, step_norms, accepted",
        "stable",
        "Residual/step history supplied by a solver that retained iteration diagnostics.",
    ),
    PlotSpec(
        "plot_sweep_convergence",
        "sweep",
        "result, filepath",
        "stable",
        "Standalone success/failure mask for a descriptor sweep.",
    ),
    PlotSpec(
        "plot_sweep_summary",
        "sweep",
        "result, tof_species, figsize",
        "stable",
        "Plot a 3-panel summary: TOF volcano, convergence map, and top coverage.",
    ),
    PlotSpec(
        "plot_tafel",
        "electrochem",
        "result, fit, equilibrium_potential",
        "stable",
        "Overpotential vs. ``log10(|j|)`` with the linear Tafel fit overlaid.",
    ),
    PlotSpec(
        "plot_volcano",
        "sweep",
        "result, observable, species",
        "stable",
        "Plot a 2D volcano map of a catalytic observable over descriptor space.",
    ),
    PlotSpec(
        "plot_volcano_summary",
        "sweep",
        "tof_surfaces, reference_materials, ncols",
        "stable",
        "Multi-panel volcano summary for multiple products.",
    ),
    PlotSpec(
        "plot_weighted_map",
        "analysis",
        "values, channel_names, channels",
        "stable",
        "Combine multiple maps into a single RGB-weighted composite image.",
    ),
    PlotSpec(
        "plot_electrochem_current_decomposition",
        "electrochem",
        "alias of plot_current_decomposition",
        "stable",
        "Compatibility alias for plot_current_decomposition.",
        alias_of="plot_current_decomposition",
    ),
    PlotSpec(
        "plot_ensemble_band",
        "uncertainty",
        "alias of plot_ensemble_confidence_band",
        "stable",
        "Compatibility alias for plot_ensemble_confidence_band.",
        alias_of="plot_ensemble_confidence_band",
    ),
    PlotSpec(
        "plot_error_vs_condition",
        "validation",
        "alias of plot_residuals",
        "stable",
        "Compatibility alias for plot_residuals.",
        alias_of="plot_residuals",
    ),
    PlotSpec(
        "plot_kmc_site_activity",
        "analysis",
        "alias of plot_site_activity_map",
        "stable",
        "Compatibility alias for plot_site_activity_map.",
        alias_of="plot_site_activity_map",
    ),
    PlotSpec(
        "plot_kmc_snapshot_grid",
        "kmc-spatial",
        "alias of plot_lattice_snapshot_grid",
        "stable",
        "Compatibility alias for plot_lattice_snapshot_grid.",
        alias_of="plot_lattice_snapshot_grid",
    ),
    PlotSpec(
        "plot_kmc_static_snapshot",
        "kmc-spatial",
        "alias of plot_lattice_snapshot",
        "stable",
        "Compatibility alias for plot_lattice_snapshot.",
        alias_of="plot_lattice_snapshot",
    ),
    PlotSpec(
        "plot_thermo_curves",
        "thermo",
        "alias of plot_thermochemistry_curves",
        "stable",
        "Compatibility alias for plot_thermochemistry_curves.",
        alias_of="plot_thermochemistry_curves",
    ),
    PlotSpec(
        "plot_thermo_segment_residuals",
        "thermo",
        "alias of plot_thermo_fit_residuals",
        "stable",
        "Compatibility alias for plot_thermo_fit_residuals.",
        alias_of="plot_thermo_fit_residuals",
    ),
    PlotSpec(
        "plot_uncertainty_distribution",
        "uncertainty",
        "alias of plot_ensemble_distribution",
        "stable",
        "Compatibility alias for plot_ensemble_distribution.",
        alias_of="plot_ensemble_distribution",
    ),
)


def _category_for_name(name: str) -> str:
    for token, category in (
        ("reactor", "reactor"),
        ("tafel", "electrochem"),
        ("polarization", "electrochem"),
        ("current", "electrochem"),
        ("faradaic", "electrochem"),
        ("kmc", "kmc"),
        ("lattice", "kmc-spatial"),
        ("occupancy", "kmc"),
        ("event", "kmc"),
        ("thermo", "thermo"),
        ("arrhenius", "thermo"),
        ("free_energy", "thermo"),
        ("sweep", "sweep"),
        ("volcano", "sweep"),
        ("coverage_map", "sweep"),
        ("uncertainty", "uncertainty"),
        ("ensemble", "uncertainty"),
        ("parity", "validation"),
        ("residual", "validation"),
        ("balance", "validation"),
    ):
        if token in name:
            return category
    return "analysis"


def _complete_specs() -> tuple[PlotSpec, ...]:
    """Return the explicit inventory; export parity is validated by tests."""
    specs = (*_PLOT_SPECS, *_EXPLICIT_PUBLIC_PLOT_SPECS)
    names = [spec.name for spec in specs]
    if len(names) != len(set(names)):
        raise RuntimeError("plot registry contains duplicate names")
    return tuple(sorted(specs, key=lambda spec: spec.name))


def list_plot_specs(*, category: str | None = None) -> tuple[PlotSpec, ...]:
    """Return the deterministic catalog covering every public plot export."""
    specs = _complete_specs()
    if category is None:
        return specs
    return tuple(spec for spec in specs if spec.category == category)


def plot_coverage_manifest() -> dict[str, tuple[str, ...]]:
    """Machine-readable chart names grouped by scientific category."""
    specs = _complete_specs()
    categories = sorted({spec.category for spec in specs})
    return {
        category: tuple(spec.name for spec in specs if spec.category == category)
        for category in categories
    }


__all__ = ["PlotSpec", "list_plot_specs", "plot_coverage_manifest"]
