#!/usr/bin/env python3
"""Lazy public plotting API and scientific visualization catalog."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # Existing public plots.
    "add_descriptor_points_to_axis": (".descriptor_points", "add_descriptor_points_to_axis"),
    "common_descriptor_points": (".descriptor_points", "common_descriptor_points"),
    "plot_descriptor_points": (".descriptor_points", "plot_descriptor_points"),
    "plot_polarization": (".electrochem", "plot_polarization"),
    "plot_tafel": (".electrochem", "plot_tafel"),
    "plot_reaction_energetics_bars": (".energetics", "plot_reaction_energetics_bars"),
    "plot_isotope_switch": (".energetics", "plot_isotope_switch"),
    "plot_fisher_information": (".energetics", "plot_fisher_information"),
    "plot_sensitivity_profile": (".energetics", "plot_sensitivity_profile"),
    "plot_flux_diagram": (".flux", "plot_flux_diagram"),
    "plot_flux_balance": (".flux", "plot_flux_balance"),
    "plot_autocorrelation": (".kmc", "plot_autocorrelation"),
    "plot_diffusion_arrhenius": (".kmc", "plot_diffusion_arrhenius"),
    "plot_event_histogram": (".kmc", "plot_event_histogram"),
    "plot_msd": (".kmc", "plot_msd"),
    "plot_occupancy_timeseries": (".kmc", "plot_occupancy_timeseries"),
    "plot_site_type_tof": (".kmc", "plot_site_type_tof"),
    "animate_lattice_snapshots": (".lattice_animation", "animate_lattice_snapshots"),
    "plot_reaction_network": (".network", "plot_reaction_network"),
    "plot_cstr_dynamics": (".reactor", "plot_cstr_dynamics"),
    "plot_reactor_network_topology": (".reactor", "plot_reactor_network_topology"),
    "plot_reactor_profile_panel": (".reactor", "plot_reactor_profile_panel"),
    "plot_scaling_error_histogram": (".scaling", "plot_scaling_error_histogram"),
    "plot_scaling_relations": (".scaling", "plot_scaling_relations"),
    "plot_drc_bars": (".sensitivity", "plot_drc_bars"),
    "plot_dsc_bars": (".sensitivity", "plot_dsc_bars"),
    "plot_reaction_order_bars": (".sensitivity", "plot_reaction_order_bars"),
    "plot_coverage_map": (".sweep", "plot_coverage_map"),
    "plot_drc_map": (".sweep", "plot_drc_map"),
    "plot_sweep_summary": (".sweep", "plot_sweep_summary"),
    "plot_volcano": (".sweep", "plot_volcano"),
    "plot_arrhenius": (".thermo", "plot_arrhenius"),
    "plot_isotherm": (".thermo", "plot_isotherm"),
    "plot_free_energy_diagram": (".thermo", "plot_free_energy_diagram"),
    "plot_free_energy_ladder": (".thermo", "plot_free_energy_ladder"),
    "plot_activity_volcano": (".volcano", "plot_activity_volcano"),
    "plot_selectivity_volcano": (".volcano", "plot_selectivity_volcano"),
    "plot_volcano_summary": (".volcano", "plot_volcano_summary"),
    "plot_weighted_map": (".weighted", "plot_weighted_map"),
    # Validation and analysis coverage.
    "plot_parity": (".diagnostics", "plot_parity"),
    "plot_residuals": (".diagnostics", "plot_residuals"),
    "plot_solver_convergence_summary": (".diagnostics", "plot_solver_convergence_summary"),
    "plot_solver_convergence_history": (".diagnostics", "plot_solver_convergence_history"),
    "plot_balance_parity": (".diagnostics", "plot_balance_parity"),
    "plot_balance_errors": (".diagnostics", "plot_balance_errors"),
    "plot_mass_balance_errors": (".diagnostics", "plot_mass_balance_errors"),
    "plot_element_balance_errors": (".diagnostics", "plot_element_balance_errors"),
    "plot_site_balance_errors": (".diagnostics", "plot_site_balance_errors"),
    "plot_energy_balance_errors": (".diagnostics", "plot_energy_balance_errors"),
    "plot_consistency_report": (".consistency", "plot_consistency_report"),
    "plot_reaction_rate_decomposition": (".energetics", "plot_reaction_rate_decomposition"),
    "plot_rate_constant_diagnostics": (".energetics", "plot_rate_constant_diagnostics"),
    "plot_partial_equilibrium_indices": (".energetics", "plot_partial_equilibrium_indices"),
    "plot_reaction_thermodynamics_panel": (".energetics", "plot_reaction_thermodynamics_panel"),
    "plot_fisher_information_ranking": (".energetics", "plot_fisher_information_ranking"),
    # Sweep, UQ, and KMC.
    "plot_sweep_convergence": (".sweep", "plot_sweep_convergence"),
    "plot_sweep_failure_summary": (".sweep", "plot_sweep_failure_summary"),
    "plot_sweep_status_maps": (".sweep", "plot_sweep_status_maps"),
    "plot_ensemble_confidence_band": (".uncertainty", "plot_ensemble_confidence_band"),
    "plot_ensemble_distribution": (".uncertainty", "plot_ensemble_distribution"),
    "plot_ensemble_parity": (".uncertainty", "plot_ensemble_parity"),
    "plot_uncertainty_surface": (".uncertainty", "plot_uncertainty_surface"),
    "plot_kmc_block_convergence": (".kmc", "plot_kmc_block_convergence"),
    "plot_replica_distribution": (".kmc", "plot_replica_distribution"),
    "plot_cumulative_event_counts": (".kmc", "plot_cumulative_event_counts"),
    "plot_kmc_steady_state_summary": (".kmc", "plot_kmc_steady_state_summary"),
    "plot_lattice_snapshot": (".spatial", "plot_lattice_snapshot"),
    "plot_lattice_snapshot_grid": (".spatial", "plot_lattice_snapshot_grid"),
    "plot_site_activity_map": (".spatial", "plot_site_activity_map"),
    "plot_site_occupancy_raster": (".spatial", "plot_site_occupancy_raster"),
    "plot_replica_spatial_statistics": (".spatial", "plot_replica_spatial_statistics"),
    # Reactor/electrochem/thermo completion.
    "plot_reactor_performance": (".reactor", "plot_reactor_performance"),
    "plot_reactor_flow_sankey": (".reactor", "plot_reactor_flow_sankey"),
    "plot_reactor_mass_transfer_profile": (".reactor", "plot_reactor_mass_transfer_profile"),
    "plot_washcoat_effectiveness": (".reactor", "plot_washcoat_effectiveness"),
    "plot_boundary_layer_profile": (".electrochem", "plot_boundary_layer_profile"),
    "plot_coupled_polarization": (".electrochem", "plot_coupled_polarization"),
    "plot_current_decomposition": (".electrochem", "plot_current_decomposition"),
    "plot_edl_profile": (".electrochem", "plot_edl_profile"),
    "plot_faradaic_efficiency": (".electrochem", "plot_faradaic_efficiency"),
    "plot_apparent_reaction_orders": (".electrochem", "plot_apparent_reaction_orders"),
    "plot_polarization_drc": (".electrochem", "plot_polarization_drc"),
    "plot_tafel_diagnostics": (".electrochem", "plot_tafel_diagnostics"),
    "plot_thermochemistry_curves": (".thermo", "plot_thermochemistry_curves"),
    "plot_thermo_fit_residuals": (".thermo", "plot_thermo_fit_residuals"),
    "plot_thermo_segment_continuity": (".thermo", "plot_thermo_segment_continuity"),
    "plot_arrhenius_residuals": (".thermo", "plot_arrhenius_residuals"),
    # Catalog.
    "PlotSpec": (".registry", "PlotSpec"),
    "list_plot_specs": (".registry", "list_plot_specs"),
    "plot_coverage_manifest": (".registry", "plot_coverage_manifest"),
    # 2D surface grids and style helpers.
    "DescriptorSurface2D": (".grid2d", "DescriptorSurface2D"),
    "DescriptorSurfaceMatrix2D": (".grid2d", "DescriptorSurfaceMatrix2D"),
    "LayoutSpec": (".style", "LayoutSpec"),
    "PlotTheme": (".style", "PlotTheme"),
    "configure_matplotlib": (".style", "configure_matplotlib"),
    "finalize_figure": (".style", "finalize_figure"),
    "get_plot_theme": (".style", "get_plot_theme"),
    "make_figure": (".style", "make_figure"),
    "nature_figsize": (".style", "nature_figsize"),
    "publication_style": (".style", "publication_style"),
    "set_default_plot_theme": (".style", "set_default_plot_theme"),
}

_ALIASES = {
    "plot_error_vs_condition": "plot_residuals",
    "plot_ensemble_band": "plot_ensemble_confidence_band",
    "plot_uncertainty_distribution": "plot_ensemble_distribution",
    "plot_kmc_static_snapshot": "plot_lattice_snapshot",
    "plot_kmc_snapshot_grid": "plot_lattice_snapshot_grid",
    "plot_kmc_site_activity": "plot_site_activity_map",
    "plot_electrochem_current_decomposition": "plot_current_decomposition",
    "plot_thermo_curves": "plot_thermochemistry_curves",
    "plot_thermo_segment_residuals": "plot_thermo_fit_residuals",
}

__all__ = sorted((*_EXPORTS, *_ALIASES))


def __getattr__(name: str) -> Any:
    target_name = _ALIASES.get(name, name)
    target = _EXPORTS.get(target_name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
