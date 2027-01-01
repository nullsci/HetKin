#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Mean-field execution helpers.

This module does not perform schema validation or compilation. It consumes
``PreparedMeanfieldRun`` objects produced by ``prepare_run()`` and adapts raw
solver outputs into stable execution-layer result types.
"""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any, Literal, cast

import jax.numpy as jnp

from hetkin.core.units import GAS_CONSTANT_J
from hetkin.meanfield import (
    BatchReactor,
    ContinuousStirredTankReactor,
    PlugFlowReactor,
    ReactorProfileWithTemperature,
)
from hetkin.meanfield.reactor_network import ReactorNetwork
from hetkin.schema import SolveMode

from .errors import FamilyMismatchError, ModeMismatchError
from .types import (
    Diagnostics,
    ExecutionStatus,
    FailureInfo,
    MeanfieldPolarizationObservables,
    MeanfieldPolarizationResult,
    MeanfieldReactorNetworkNodeObservables,
    MeanfieldReactorNetworkObservables,
    MeanfieldReactorNetworkResult,
    MeanfieldReactorProfileObservables,
    MeanfieldReactorProfileResult,
    MeanfieldSteadyStateObservables,
    MeanfieldSteadyStateResult,
    MeanfieldTransientObservables,
    MeanfieldTransientResult,
    PreparedMeanfieldRun,
    PreparedReactorNetworkRun,
)


def run_steady_state(prepared_run: PreparedMeanfieldRun) -> MeanfieldSteadyStateResult:
    """Execute one prepared mean-field steady-state run.

    This runner intentionally consumes the public mean-field steady-state API
    instead of reaching into solver internals directly. Compile remains
    responsible for state/numerics construction; execution only wires them into
    a reproducible run contract.
    """

    _require_meanfield_mode(prepared_run, expected_mode=SolveMode.STEADY_STATE)
    started = time.perf_counter()
    try:
        solution = prepared_run.model.solve_steady_state(
            initial_guess=prepared_run.initial_state.surface_coverages,
            parameters=prepared_run.runtime_parameters,
            temperature=prepared_run.model.temperature,
            gas_partial_pressures=prepared_run.model.gas_partial_pressures,
            max_iterations=prepared_run.runtime_options.max_iterations,
            tolerance=prepared_run.runtime_options.tolerance,
            solver_method=prepared_run.runtime_options.solver_method,
        )
        residual_norm = solution.residual_norm
        converged = solution.converged
        status = ExecutionStatus.SUCCEEDED if converged else ExecutionStatus.NOT_CONVERGED
        notes: tuple[str, ...] = ()
        if not converged:
            if residual_norm is None or not solution.coverages or not solution.net_rates:
                notes = ("meanfield_non_finite_runtime_output",)
            else:
                # Finite but non-converged: keep the result, flag it.  The
                # residual norm and iteration count ride in Diagnostics.
                notes = (
                    "meanfield_not_converged",
                    f"solver_method={prepared_run.runtime_options.solver_method}",
                )
        diagnostics = Diagnostics(
            iterations=int(solution.iterations),
            residual_norm=residual_norm,
            dynamically_stable=getattr(solution, "dynamically_stable", None),
            leading_jacobian_eigenvalue=getattr(solution, "leading_jacobian_eigenvalue", None),
            jacobian_condition_number=getattr(solution, "jacobian_condition_number", None),
            jacobian_rank=getattr(solution, "jacobian_rank", None),
            wall_time_s=time.perf_counter() - started,
            notes=notes,
            capability_snapshot=_capability_snapshot(prepared_run),
        )
        observables = MeanfieldSteadyStateObservables(
            surface_coverages=dict(solution.coverages),
            net_rates=dict(solution.net_rates),
        )
        return MeanfieldSteadyStateResult(
            status=status,
            converged=converged,
            metadata=prepared_run.metadata,
            diagnostics=diagnostics,
            observables=observables,
        )
    except Exception as exc:  # pragma: no cover - failure path is unit-tested via mocking.
        return MeanfieldSteadyStateResult(
            status=ExecutionStatus.FAILED,
            converged=False,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            ),
            failure=_build_failure_info(
                exc,
                stage="run",
                status_code="meanfield.execution_failed",
                remediation_hint=(
                    "Inspect reaction kinetics, thermo inputs, and initial coverages; "
                    "then rerun `hetkin validate --run` on the same case."
                ),
            ),
        )


def run_transient(prepared_run: PreparedMeanfieldRun) -> MeanfieldTransientResult:
    """Execute one prepared mean-field transient run."""

    _require_meanfield_mode(prepared_run, expected_mode=SolveMode.TRANSIENT)
    started = time.perf_counter()
    try:
        transient_kwargs = prepared_run.runtime_options.transient_kwargs()
        final_time = float(transient_kwargs["final_time"])
        num_points = int(transient_kwargs["num_points"])
        if _should_use_batch_reactor(prepared_run):
            times_s, surface_coverages, net_rates = _run_batch_reactor_transient(
                prepared_run,
                final_time=final_time,
                num_points=num_points,
            )
        else:
            solution = prepared_run.model.integrate_transient(
                initial_coverages=prepared_run.initial_state.surface_coverages,
                final_time=final_time,
                num_points=num_points,
                parameters=prepared_run.runtime_parameters,
            )
            times_s = tuple(float(value) for value in solution.times.tolist())
            surface_coverages = {}
            for idx in prepared_run.model.network.surface_indices:
                surface_coverages[prepared_run.model.network.species_names[idx]] = tuple(
                    float(value) for value in solution.species_coverages[:, idx].tolist()
                )
            net_rates = {
                label: tuple(float(value) for value in solution.net_rates[:, index].tolist())
                for index, label in enumerate(solution.reaction_labels)
            }
        diagnostics = Diagnostics(
            final_time_s=times_s[-1],
            sample_count=len(times_s),
            wall_time_s=time.perf_counter() - started,
            capability_snapshot=_capability_snapshot(prepared_run),
        )
        observables = MeanfieldTransientObservables(
            times_s=times_s,
            surface_coverages=surface_coverages,
            net_rates=net_rates,
        )
        return MeanfieldTransientResult(
            status=ExecutionStatus.SUCCEEDED,
            metadata=prepared_run.metadata,
            diagnostics=diagnostics,
            observables=observables,
        )
    except Exception as exc:  # pragma: no cover - failure path is unit-tested via mocking.
        return MeanfieldTransientResult(
            status=ExecutionStatus.FAILED,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            ),
            failure=_build_failure_info(
                exc,
                stage="run",
                status_code="meanfield.execution_failed",
                remediation_hint=(
                    "Inspect transient numerics, runtime reactor contract, and initial "
                    "state; then rerun `hetkin validate --run`."
                ),
            ),
        )


def run_polarization_curve(prepared_run: PreparedMeanfieldRun) -> MeanfieldPolarizationResult:
    """Execute polarization sweep from ``problem.metadata['polarization_sweep']``."""

    import numpy as np

    from hetkin.electrochem import ElectrochemicalMicrokineticModel

    _require_meanfield_mode(prepared_run, expected_mode=SolveMode.POLARIZATION)
    started = time.perf_counter()
    try:
        model = prepared_run.model
        if not isinstance(model, ElectrochemicalMicrokineticModel):
            raise TypeError("polarization mode requires ElectrochemicalMicrokineticModel")
        contract = prepared_run.compiled_problem.definition.polarization
        if contract is None:
            raise ValueError(
                "polarization mode requires a typed ProblemDefinition.polarization contract"
            )
        u_min = contract.u_min
        u_max = contract.u_max
        n_points = contract.n_points
        site_density = contract.site_density_per_cm2
        n_electrons = dict(contract.n_electrons)
        potentials = [float(value) for value in np.linspace(u_min, u_max, n_points)]
        result = model.polarization_sweep(
            potentials,
            n_electrons=n_electrons,
            site_density_per_cm2=site_density,
            warm_start=True,
        )
        fit_payload: dict[str, object] | None = None
        if contract.eta_min is not None and contract.eta_max is not None:
            fit = model.tafel_analysis(
                result,
                eta_window=(contract.eta_min, contract.eta_max),
                equilibrium_potential=contract.equilibrium_potential,
            )
            fit_payload = {
                "tafel_slope_mV_per_dec": float(fit.tafel_slope_mV_per_dec),
                "exchange_current_density": float(fit.exchange_current_density),
                "eta_window": list(fit.eta_window),
                "r_squared": float(fit.r_squared),
            }
        coverages = {
            str(k): tuple(float(x) for x in np.asarray(v).tolist())
            for k, v in result.coverages.items()
        }
        observables = MeanfieldPolarizationObservables(
            potentials_V=tuple(float(x) for x in np.asarray(result.potentials).tolist()),
            current_densities_A_per_cm2=tuple(
                float(x) for x in np.asarray(result.current_densities).tolist()
            ),
            coverages=coverages,
            temperature_K=float(result.temperature),
            pH=float(result.pH),
            tafel_fit=fit_payload,
        )
        diagnostics = Diagnostics(
            sample_count=len(observables.potentials_V),
            wall_time_s=time.perf_counter() - started,
            capability_snapshot=_capability_snapshot(prepared_run),
        )
        return MeanfieldPolarizationResult(
            status=ExecutionStatus.SUCCEEDED,
            metadata=prepared_run.metadata,
            diagnostics=diagnostics,
            observables=observables,
        )
    except Exception as exc:  # pragma: no cover
        return MeanfieldPolarizationResult(
            status=ExecutionStatus.FAILED,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            ),
            failure=_build_failure_info(
                exc,
                stage="run",
                status_code="meanfield.polarization.execution_failed",
                remediation_hint=(
                    "Define ProblemDefinition.polarization with u_min, u_max, "
                    "site_density_per_cm2, and optional n_electrons / Tafel window fields."
                ),
            ),
        )


def run_reactor_network(
    prepared_run: PreparedReactorNetworkRun,
) -> MeanfieldReactorNetworkResult:
    """Execute one prepared reactor-network run (experimental).

    The graph is assembled and time-integrated with diffrax (see
    :mod:`hetkin.meanfield.reactor_network`); observables are adapted per
    node.  Capability level: experimental, no parity claim against Cantera.
    """

    _require_reactor_network_run(prepared_run)
    started = time.perf_counter()
    try:
        network_def = prepared_run.network_def
        final_time = (
            float(network_def.final_time_s)
            if network_def.final_time_s is not None
            else float(prepared_run.runtime_options.transient_kwargs()["final_time"])
        )
        num_points = (
            int(network_def.time_points)
            if network_def.time_points > 1
            else int(prepared_run.runtime_options.transient_kwargs()["num_points"])
        )
        network = ReactorNetwork(
            prepared_run.model,
            network_def,
            parameters=prepared_run.runtime_parameters,
        )
        solution = network.solve(t_end=final_time, num_points=num_points)
        times_s = tuple(float(value) for value in solution.times.tolist())
        nodes: dict[str, MeanfieldReactorNetworkNodeObservables] = {}
        for node_id, node_solution in solution.nodes.items():
            surface_coverages: dict[str, tuple[float, ...]] = {}
            for column_index, species in enumerate(node_solution.surface_species):
                surface_coverages[species] = tuple(
                    float(value)
                    for value in node_solution.surface_coverages[:, column_index].tolist()
                )
            gas_mole_fractions: dict[str, tuple[float, ...]] = {}
            if node_solution.molar_flows is not None:
                rows = node_solution.molar_flows
                gas_species = node_solution.gas_species
            elif node_solution.molar_amounts is not None:
                rows = node_solution.molar_amounts
                gas_species = node_solution.gas_species
            else:  # pragma: no cover - every node carries at least one gas field
                rows = None
                gas_species = ()
            if rows is not None:
                clipped = rows.clip(min=0.0)
                totals = clipped.sum(axis=1, keepdims=True).clip(min=1.0e-30)
                fractions = clipped / totals
                for column_index, species in enumerate(gas_species):
                    gas_mole_fractions[species] = tuple(
                        float(value) for value in fractions[:, column_index].tolist()
                    )
            molar_flows = None
            if node_solution.molar_flows is not None:
                molar_flows = {
                    species: tuple(
                        float(value)
                        for value in node_solution.molar_flows[:, column_index].tolist()
                    )
                    for column_index, species in enumerate(gas_species)
                }
            molar_amounts = None
            if node_solution.molar_amounts is not None:
                molar_amounts = {
                    species: tuple(
                        float(value)
                        for value in node_solution.molar_amounts[:, column_index].tolist()
                    )
                    for column_index, species in enumerate(gas_species)
                }
            temperatures = None
            if node_solution.gas_temperatures_k is not None:
                temperatures = tuple(
                    float(value) for value in node_solution.gas_temperatures_k.tolist()
                )
            nodes[node_id] = MeanfieldReactorNetworkNodeObservables(
                reactor_type=node_solution.node_type,
                surface_coverages=surface_coverages,
                gas_mole_fractions=gas_mole_fractions,
                molar_flows=molar_flows,
                molar_amounts=molar_amounts,
                gas_temperatures_k=temperatures,
            )
        observables = MeanfieldReactorNetworkObservables(
            times_s=times_s,
            nodes=nodes,
        )
        diagnostics = Diagnostics(
            final_time_s=times_s[-1],
            sample_count=len(times_s),
            wall_time_s=time.perf_counter() - started,
            notes=(
                "experimental_reactor_network",
                f"nodes={len(network_def.nodes)}",
                f"devices={len(network_def.devices)}",
            ),
            capability_snapshot={
                "family": prepared_run.metadata.solver_family.value,
                "mode": prepared_run.metadata.mode.value,
                "runtime_contract": "reactor_network",
                "capability_level": "experimental",
                "reactor_network": {
                    "nodes": len(network_def.nodes),
                    "devices": len(network_def.devices),
                },
            },
        )
        return MeanfieldReactorNetworkResult(
            status=ExecutionStatus.SUCCEEDED,
            metadata=prepared_run.metadata,
            diagnostics=diagnostics,
            observables=observables,
        )
    except Exception as exc:  # pragma: no cover - failure path is unit-tested via mocking.
        return MeanfieldReactorNetworkResult(
            status=ExecutionStatus.FAILED,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot={
                    "family": prepared_run.metadata.solver_family.value,
                    "mode": prepared_run.metadata.mode.value,
                    "runtime_contract": "reactor_network",
                    "capability_level": "experimental",
                },
            ),
            failure=_build_failure_info(
                exc,
                stage="run",
                status_code="meanfield.reactor_network.execution_failed",
                remediation_hint=(
                    "Inspect the reactor_network definition in problem metadata "
                    "(node/device references, split fractions, energy options) "
                    "and the network integration tolerance settings."
                ),
            ),
        )


def _require_reactor_network_run(prepared_run: PreparedReactorNetworkRun) -> None:
    if not isinstance(prepared_run, PreparedReactorNetworkRun):
        raise FamilyMismatchError("reactor-network runner requires PreparedReactorNetworkRun")
    if prepared_run.mode is not SolveMode.REACTOR_PROFILE:
        raise ModeMismatchError(
            "reactor-network prepared run must use REACTOR_PROFILE mode, got "
            f"{prepared_run.mode.value!r}"
        )


def run_reactor_profile(prepared_run: PreparedMeanfieldRun) -> MeanfieldReactorProfileResult:
    """Execute one prepared mean-field reactor-profile run.

    Supported reactor lanes (mean-field, bounded):

    - ``batch`` / ``cstr`` / ``pfr`` with ``reactor_mode=isothermal``
    - ``batch`` with ``reactor_mode=tpd`` (temperature-programmed desorption)
    - ``pfr`` with ``reactor_mode=nonadiabatic`` (energy balance)
    """

    _require_meanfield_mode(prepared_run, expected_mode=SolveMode.REACTOR_PROFILE)
    started = time.perf_counter()
    try:
        _validate_reactor_profile_contract(prepared_run.reactor_contract)
        contract = prepared_run.reactor_contract
        assert contract is not None
        needs_final_time = (
            contract.reactor_mode
            not in {
                "tpd",
                "nonadiabatic",
                "mass_transfer",
                "axial_dispersion",
                "washcoat_1d",
            }
            or contract.reactor_type == "cstr"
        )
        if needs_final_time or prepared_run.runtime_options.transient_end_time_s is not None:
            transient_kwargs = prepared_run.runtime_options.transient_kwargs()
            final_time = float(transient_kwargs["final_time"])
            num_points = int(transient_kwargs["num_points"])
        else:
            final_time = 0.0
            num_points = int(prepared_run.runtime_options.transient_time_points)

        gas_temperatures: tuple[float, ...] | None = None
        coordinate_name = ""
        coordinate_values: Sequence[float] = ()
        surface_coverages: dict[str, tuple[float, ...]] = {}
        gas_mole_fractions: dict[str, tuple[float, ...]] = {}
        molar_amounts: dict[str, tuple[float, ...]] | None = None
        molar_flows: dict[str, tuple[float, ...]] | None = None
        if contract.reactor_mode == "tpd":
            coordinate_values, surface_coverages, gas_mole_fractions, gas_temperatures = (
                _run_batch_tpd_profile(prepared_run, num_points=num_points)
            )
            coordinate_name = "time_s"
        elif contract.reactor_mode == "nonadiabatic" and contract.reactor_type == "pfr":
            coordinate_values, surface_coverages, gas_mole_fractions, gas_temperatures = (
                _run_pfr_nonadiabatic_profile(
                    prepared_run,
                    num_points=num_points,
                )
            )
            coordinate_name = "axial_position_m"
        elif contract.reactor_mode in {"mass_transfer", "axial_dispersion", "washcoat_1d"}:
            (
                coordinate_values,
                surface_coverages,
                gas_mole_fractions,
                molar_amounts,
                molar_flows,
                transport_extras,
            ) = _run_transport_coupled_reactor_profile(
                prepared_run,
                final_time=final_time,
                num_points=num_points,
            )
            coordinate_name = "time_s" if contract.reactor_type == "cstr" else "axial_position_m"
            observables = MeanfieldReactorProfileObservables(
                coordinate_name=coordinate_name,
                coordinate_values=coordinate_values,
                surface_coverages=surface_coverages,
                gas_mole_fractions=gas_mole_fractions,
                molar_amounts=molar_amounts,
                molar_flows=molar_flows,
                gas_temperatures_k=gas_temperatures,
                reactor_type=contract.reactor_type,
                reactor_mode=contract.reactor_mode,
                site_loading_mol=contract.site_loading_mol,
                **transport_extras,
            )
            diagnostics = Diagnostics(
                final_time_s=coordinate_values[-1],
                sample_count=len(coordinate_values),
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            )
            return MeanfieldReactorProfileResult(
                status=ExecutionStatus.SUCCEEDED,
                metadata=prepared_run.metadata,
                diagnostics=diagnostics,
                observables=observables,
            )
        elif contract.reactor_type == "batch":
            coordinate_values, surface_coverages, gas_mole_fractions, molar_amounts, molar_flows = (
                _run_batch_reactor_profile(
                    prepared_run,
                    final_time=final_time,
                    num_points=num_points,
                )
            )
            coordinate_name = "time_s"
            observables = MeanfieldReactorProfileObservables(
                coordinate_name=coordinate_name,
                coordinate_values=coordinate_values,
                surface_coverages=surface_coverages,
                gas_mole_fractions=gas_mole_fractions,
                molar_amounts=molar_amounts,
                molar_flows=molar_flows,
                gas_temperatures_k=gas_temperatures,
                reactor_type=contract.reactor_type,
                reactor_mode=contract.reactor_mode,
                site_loading_mol=contract.site_loading_mol,
            )
            diagnostics = Diagnostics(
                final_time_s=coordinate_values[-1],
                sample_count=len(coordinate_values),
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            )
            return MeanfieldReactorProfileResult(
                status=ExecutionStatus.SUCCEEDED,
                metadata=prepared_run.metadata,
                diagnostics=diagnostics,
                observables=observables,
            )
        elif contract.reactor_type == "cstr":
            coordinate_values, surface_coverages, gas_mole_fractions, molar_amounts, molar_flows = (
                _run_cstr_reactor_profile(
                    prepared_run,
                    final_time=final_time,
                    num_points=num_points,
                )
            )
            coordinate_name = "time_s"
            observables = MeanfieldReactorProfileObservables(
                coordinate_name=coordinate_name,
                coordinate_values=coordinate_values,
                surface_coverages=surface_coverages,
                gas_mole_fractions=gas_mole_fractions,
                molar_amounts=molar_amounts,
                molar_flows=molar_flows,
                gas_temperatures_k=gas_temperatures,
                reactor_type=contract.reactor_type,
                reactor_mode=contract.reactor_mode,
                site_loading_mol=contract.site_loading_mol,
            )
            diagnostics = Diagnostics(
                final_time_s=coordinate_values[-1],
                sample_count=len(coordinate_values),
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            )
            return MeanfieldReactorProfileResult(
                status=ExecutionStatus.SUCCEEDED,
                metadata=prepared_run.metadata,
                diagnostics=diagnostics,
                observables=observables,
            )
        elif contract.reactor_type == "pfr":
            coordinate_values, surface_coverages, gas_mole_fractions, molar_amounts, molar_flows = (
                _run_pfr_reactor_profile(
                    prepared_run,
                    num_points=num_points,
                )
            )
            coordinate_name = "axial_position_m"
            observables = MeanfieldReactorProfileObservables(
                coordinate_name=coordinate_name,
                coordinate_values=coordinate_values,
                surface_coverages=surface_coverages,
                gas_mole_fractions=gas_mole_fractions,
                molar_amounts=molar_amounts,
                molar_flows=molar_flows,
                gas_temperatures_k=gas_temperatures,
                reactor_type=contract.reactor_type,
                reactor_mode=contract.reactor_mode,
                site_loading_mol=contract.site_loading_mol,
            )
            diagnostics = Diagnostics(
                final_time_s=coordinate_values[-1],
                sample_count=len(coordinate_values),
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            )
            return MeanfieldReactorProfileResult(
                status=ExecutionStatus.SUCCEEDED,
                metadata=prepared_run.metadata,
                diagnostics=diagnostics,
                observables=observables,
            )
        if not coordinate_values:
            raise ValueError("reactor profile produced no coordinate values")
        observables = MeanfieldReactorProfileObservables(
            coordinate_name=coordinate_name,
            coordinate_values=tuple(coordinate_values),
            surface_coverages=surface_coverages,
            gas_mole_fractions=gas_mole_fractions,
            molar_amounts=None,
            molar_flows=None,
            gas_temperatures_k=gas_temperatures,
            reactor_type=contract.reactor_type,
            reactor_mode=contract.reactor_mode,
            site_loading_mol=contract.site_loading_mol,
        )
        diagnostics = Diagnostics(
            final_time_s=coordinate_values[-1],
            sample_count=len(coordinate_values),
            wall_time_s=time.perf_counter() - started,
            capability_snapshot=_capability_snapshot(prepared_run),
        )
        return MeanfieldReactorProfileResult(
            status=ExecutionStatus.SUCCEEDED,
            metadata=prepared_run.metadata,
            diagnostics=diagnostics,
            observables=observables,
        )
    except Exception as exc:  # pragma: no cover - failure path is unit-tested via mocking.
        return MeanfieldReactorProfileResult(
            status=ExecutionStatus.FAILED,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot=_capability_snapshot(prepared_run),
            ),
            failure=_build_failure_info(
                exc,
                stage="run",
                status_code="meanfield.reactor_profile.execution_failed",
                remediation_hint=(
                    "Inspect reactor_contract metadata (type, mode, flows, residence_time, "
                    "length, space_time, site_loading_mol, and optional TPD / nonadiabatic fields)."
                ),
            ),
        )


def _validate_reactor_profile_contract(contract: Any) -> None:
    if contract is None:
        raise ValueError("reactor_profile execution requires a compiled reactor contract")
    rt = str(contract.reactor_type)
    rm = str(contract.reactor_mode)
    if rm == "isothermal":
        if rt not in {"batch", "cstr", "pfr"}:
            raise ValueError(
                f"isothermal reactor_profile supports reactor_type batch/cstr/pfr, got {rt!r}"
            )
        if contract.site_loading_mol is None or float(contract.site_loading_mol) <= 0.0:
            raise ValueError("reactor_profile requires positive site_loading_mol")
        if rt == "batch":
            if contract.initial_gas_moles is None:
                raise ValueError("batch isothermal reactor_profile requires initial_gas_moles")
        elif rt == "cstr":
            if contract.feed_molar_flows is None or contract.residence_time_s is None:
                raise ValueError(
                    "cstr reactor_profile requires feed_molar_flows and residence_time_s"
                )
        elif rt == "pfr" and (
            contract.inlet_molar_flows is None
            or contract.length_m is None
            or contract.space_time_s is None
        ):
            raise ValueError(
                "pfr reactor_profile requires inlet_molar_flows, length_m, and space_time_s"
            )
    elif rm == "tpd":
        if rt != "batch":
            raise ValueError("tpd reactor_profile currently supports batch reactor_type only")
        if (
            contract.tpd_T_start_k is None
            or contract.tpd_T_end_k is None
            or contract.tpd_ramp_rate_k_per_s is None
        ):
            raise ValueError(
                "tpd reactor_profile requires tpd T_start_k, T_end_k, ramp_rate_k_per_s"
            )
    elif rm == "nonadiabatic":
        if rt != "pfr":
            raise ValueError(
                "nonadiabatic reactor_profile currently supports pfr reactor_type only"
            )
        if (
            contract.inlet_molar_flows is None
            or contract.length_m is None
            or contract.space_time_s is None
            or contract.reaction_enthalpies_ev is None
            or contract.heat_capacity_j_per_mol_k is None
            or contract.molar_density_mol_per_m3 is None
        ):
            raise ValueError(
                "nonadiabatic pfr requires inlet_molar_flows, length_m, space_time_s, "
                "reaction_enthalpies_ev, heat_capacity_j_per_mol_k, molar_density_mol_per_m3"
            )
        h = float(contract.heat_transfer_coefficient_w_m2_k or 0.0)
        if h > 0.0 and contract.wall_temperature_k is None:
            raise ValueError("nonadiabatic pfr with heat transfer requires wall_temperature_k")
    elif rm == "mass_transfer":
        if rt not in {"pfr", "cstr"}:
            raise ValueError("mass_transfer reactor_profile supports pfr or cstr reactor_type")
        if contract.site_loading_mol is None or float(contract.site_loading_mol) <= 0.0:
            raise ValueError("mass_transfer reactor_profile requires positive site_loading_mol")
        tr = contract.transport or {}
        if tr.get("mass_transfer_conductances") is None:
            raise ValueError(
                "mass_transfer reactor_profile requires transport.mass_transfer_conductances"
            )
        if rt == "pfr" and (
            contract.inlet_molar_flows is None
            or contract.length_m is None
            or contract.space_time_s is None
        ):
            raise ValueError(
                "mass_transfer pfr requires inlet_molar_flows, length_m, and space_time_s"
            )
        if rt == "cstr" and (
            contract.feed_molar_flows is None or contract.residence_time_s is None
        ):
            raise ValueError("mass_transfer cstr requires feed_molar_flows and residence_time_s")
    elif rm == "axial_dispersion":
        if rt != "pfr":
            raise ValueError("axial_dispersion reactor_profile supports pfr reactor_type only")
        if contract.site_loading_mol is None or float(contract.site_loading_mol) <= 0.0:
            raise ValueError("axial_dispersion pfr requires positive site_loading_mol")
        if contract.inlet_molar_flows is None or contract.length_m is None:
            raise ValueError("axial_dispersion pfr requires inlet_molar_flows and length_m")
        tr = contract.transport or {}
        has_pe = tr.get("peclet_number") is not None
        has_vel = (
            tr.get("superficial_velocity_m_s") is not None
            and tr.get("axial_dispersion_m2_s") is not None
        )
        if not (has_pe or has_vel):
            raise ValueError(
                "axial_dispersion pfr requires transport.peclet_number or "
                "(superficial_velocity_m_s, axial_dispersion_m2_s)"
            )
    elif rm == "washcoat_1d":
        if rt != "pfr":
            raise ValueError("washcoat_1d reactor_profile supports pfr reactor_type only")
        if contract.site_loading_mol is None or float(contract.site_loading_mol) <= 0.0:
            raise ValueError("washcoat_1d pfr requires positive site_loading_mol")
        if (
            contract.inlet_molar_flows is None
            or contract.length_m is None
            or contract.space_time_s is None
        ):
            raise ValueError(
                "washcoat_1d pfr requires inlet_molar_flows, length_m, and space_time_s"
            )
        tr = contract.transport or {}
        for req in (
            "radius_m",
            "effective_diffusivities_m2_s",
            "site_concentration_mol_m3",
        ):
            if tr.get(req) is None:
                raise ValueError(f"washcoat_1d pfr requires transport.{req}")
    else:
        raise ValueError(f"unsupported reactor_mode {rm!r} for reactor_profile")


def _require_meanfield_mode(
    prepared_run: PreparedMeanfieldRun,
    *,
    expected_mode: SolveMode,
) -> None:
    if not isinstance(prepared_run, PreparedMeanfieldRun):
        raise FamilyMismatchError("mean-field runner requires PreparedMeanfieldRun")
    if prepared_run.mode is not expected_mode:
        raise ModeMismatchError(
            f"mean-field prepared run mode {prepared_run.mode.value!r} does not match {expected_mode.value!r}"
        )


def _should_use_batch_reactor(prepared_run: PreparedMeanfieldRun) -> bool:
    contract = prepared_run.reactor_contract
    if contract is None:
        return False
    return (
        contract.reactor_type == "batch"
        and contract.reactor_mode == "isothermal"
        and contract.initial_gas_moles is not None
        and contract.site_loading_mol is not None
        and contract.site_loading_mol > 0.0
    )


def _run_batch_reactor_transient(
    prepared_run: PreparedMeanfieldRun,
    *,
    final_time: float,
    num_points: int,
) -> tuple[tuple[float, ...], dict[str, tuple[float, ...]], dict[str, tuple[float, ...]]]:
    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.initial_gas_moles is not None
    assert contract.site_loading_mol is not None

    reactor = BatchReactor(
        prepared_run.model,
        site_loading_mol=float(contract.site_loading_mol),
    )
    profile = reactor.run(
        initial_moles=contract.initial_gas_moles,
        final_time=final_time,
        num_points=num_points,
        initial_surface_coverages=prepared_run.initial_state.surface_coverages,
        volume_m3=contract.volume_m3,
        parameters=prepared_run.runtime_parameters,
    )
    times_s = tuple(float(value) for value in profile.coordinate.tolist())
    surface_indices = tuple(prepared_run.model.network.surface_indices)
    surface_species = tuple(
        prepared_run.model.network.species_names[idx] for idx in surface_indices
    )
    surface_coverages = {
        species: tuple(
            float(value) for value in profile.surface_coverages[:, column_index].tolist()
        )
        for species, column_index in zip(surface_species, surface_indices, strict=True)
    }
    gas_partial_pressures = _gas_partial_pressures_history(prepared_run, profile)
    net_rates = {
        label: tuple(float(value) for value in values)
        for label, values in _net_rates_history(
            prepared_run,
            profile=profile,
            gas_partial_pressures=gas_partial_pressures,
        ).items()
    }
    return times_s, surface_coverages, net_rates


def _run_batch_reactor_profile(
    prepared_run: PreparedMeanfieldRun,
    *,
    final_time: float,
    num_points: int,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]] | None,
    dict[str, tuple[float, ...]] | None,
]:
    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.initial_gas_moles is not None
    assert contract.site_loading_mol is not None

    reactor = BatchReactor(
        prepared_run.model,
        site_loading_mol=float(contract.site_loading_mol),
    )
    profile = reactor.run(
        initial_moles=contract.initial_gas_moles,
        final_time=final_time,
        num_points=num_points,
        initial_surface_coverages=prepared_run.initial_state.surface_coverages,
        volume_m3=contract.volume_m3,
        parameters=prepared_run.runtime_parameters,
    )
    coordinate_values, surface_coverages = _reactor_profile_coverage_series(prepared_run, profile)
    gas_mole_fractions = _gas_mole_fraction_history(profile)
    molar_amounts = _molar_row_series(profile.molar_amounts, profile.gas_species)
    molar_flows = _molar_row_series(profile.molar_flows, profile.gas_species)
    return coordinate_values, surface_coverages, gas_mole_fractions, molar_amounts, molar_flows


def _reactor_profile_coverage_series(
    prepared_run: PreparedMeanfieldRun,
    profile: Any,
) -> tuple[tuple[float, ...], dict[str, tuple[float, ...]]]:
    """Coordinate and per-species coverage columns shared by all reactor profiles.

    ``profile.surface_coverages`` columns are aligned to the *network* species
    ordering (jax.vmap(model.full_coverages)); map each surface species to its
    network column index via ``network.surface_indices`` instead of enumerating
    ``profile.surface_species`` (which is (gas, adsorbate, site) ordered and
    would mislabel every column).
    """
    coordinate_values = tuple(float(value) for value in profile.coordinate.tolist())
    surface_indices = tuple(prepared_run.model.network.surface_indices)
    surface_species = tuple(
        prepared_run.model.network.species_names[idx] for idx in surface_indices
    )
    surface_coverages = {
        species: tuple(float(value) for value in profile.surface_coverages[:, idx].tolist())
        for species, idx in zip(surface_species, surface_indices, strict=True)
    }
    return coordinate_values, surface_coverages


def _molar_row_series(
    matrix: Any,
    gas_species: tuple[str, ...],
) -> dict[str, tuple[float, ...]] | None:
    if matrix is None:
        return None
    return {
        species: tuple(float(value) for value in matrix[:, idx].tolist())
        for idx, species in enumerate(gas_species)
    }


def _gas_fractions_from_molar_rows(
    matrix: Any, gas_species: tuple[str, ...]
) -> dict[str, tuple[float, ...]]:
    if matrix is None:
        return {}
    clipped = matrix.clip(min=0.0)
    totals = clipped.sum(axis=1, keepdims=True).clip(min=1.0e-30)
    fracs = clipped / totals
    return {
        species: tuple(float(value) for value in fracs[:, idx].tolist())
        for idx, species in enumerate(gas_species)
    }


def _run_cstr_reactor_profile(
    prepared_run: PreparedMeanfieldRun,
    *,
    final_time: float,
    num_points: int,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]] | None,
    dict[str, tuple[float, ...]] | None,
]:
    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.feed_molar_flows is not None
    assert contract.residence_time_s is not None
    assert contract.site_loading_mol is not None

    reactor = ContinuousStirredTankReactor(
        prepared_run.model,
        site_loading_mol=float(contract.site_loading_mol),
    )
    profile = reactor.solve(
        feed_molar_flows=contract.feed_molar_flows,
        residence_time=float(contract.residence_time_s),
        final_time=final_time,
        num_points=num_points,
        initial_surface_coverages=prepared_run.initial_state.surface_coverages,
    )
    return _extract_reactor_profile_series(prepared_run, profile)


def _run_pfr_reactor_profile(
    prepared_run: PreparedMeanfieldRun,
    *,
    num_points: int,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]] | None,
    dict[str, tuple[float, ...]] | None,
]:
    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.inlet_molar_flows is not None
    assert contract.length_m is not None
    assert contract.space_time_s is not None
    assert contract.site_loading_mol is not None

    reactor = PlugFlowReactor(prepared_run.model, site_loading_mol=float(contract.site_loading_mol))
    profile = reactor.solve(
        inlet_molar_flows=contract.inlet_molar_flows,
        length=float(contract.length_m),
        space_time=float(contract.space_time_s),
        num_points=num_points,
        initial_surface_coverages=prepared_run.initial_state.surface_coverages,
    )
    return _extract_reactor_profile_series(prepared_run, profile)


def _extract_reactor_profile_series(
    prepared_run: PreparedMeanfieldRun,
    profile: Any,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]] | None,
    dict[str, tuple[float, ...]] | None,
]:
    coordinate_values, surface_coverages = _reactor_profile_coverage_series(prepared_run, profile)
    gas_mole_fractions = _gas_fractions_from_molar_rows(profile.molar_flows, profile.gas_species)
    molar_flows = _molar_row_series(profile.molar_flows, profile.gas_species)
    return coordinate_values, surface_coverages, gas_mole_fractions, None, molar_flows


def _extract_1d_transport_observables(profile: Any) -> dict[str, Any]:
    gas_species = tuple(profile.gas_species)
    surf_p = getattr(profile, "surface_pressures_bar", None)
    if surf_p is None:
        surf_p = getattr(profile, "washcoat_surface_pressures_bar", None)
    peclet_raw = getattr(profile, "peclet_numbers", None)
    peclet = (
        None
        if peclet_raw is None
        else {sp: float(val) for sp, val in zip(gas_species, peclet_raw.tolist(), strict=True)}
    )
    radius_raw = getattr(profile, "washcoat_radius_m", None)
    radial_raw = getattr(profile, "washcoat_radial_profiles_bar", None)
    washcoat_radius = None if radius_raw is None else tuple(float(v) for v in radius_raw.tolist())
    washcoat_radial = None if radial_raw is None else _molar_row_series(radial_raw[-1], gas_species)
    return {
        "bulk_pressures_bar": _molar_row_series(
            getattr(profile, "bulk_pressures_bar", None), gas_species
        ),
        "surface_pressures_bar": _molar_row_series(surf_p, gas_species),
        "carberry_numbers": _molar_row_series(
            getattr(profile, "carberry_numbers", None), gas_species
        ),
        "effectiveness_factors": _molar_row_series(
            getattr(profile, "effectiveness_factors", None), gas_species
        ),
        "peclet_numbers": peclet,
        "washcoat_radius_m": washcoat_radius,
        "washcoat_radial_pressures_bar": washcoat_radial,
    }


def _run_transport_coupled_reactor_profile(
    prepared_run: PreparedMeanfieldRun,
    *,
    final_time: float,
    num_points: int,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]] | None,
    dict[str, tuple[float, ...]] | None,
    dict[str, Any],
]:
    from hetkin.meanfield.mass_transfer import PorousWashcoat1D

    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.site_loading_mol is not None
    tr = dict(contract.transport or {})
    loading = float(contract.site_loading_mol)
    p_bar = tr.get("total_pressure_bar")
    total_p = None if p_bar is None else float(cast(Any, p_bar))

    if contract.reactor_mode == "mass_transfer" and contract.reactor_type == "pfr":
        reactor = PlugFlowReactor(prepared_run.model, site_loading_mol=loading)
        profile = reactor.solve_with_mass_transfer(
            inlet_molar_flows=cast(Any, contract.inlet_molar_flows),
            length=float(cast(Any, contract.length_m)),
            space_time=float(cast(Any, contract.space_time_s)),
            mass_transfer_conductances=cast(Any, tr["mass_transfer_conductances"]),
            num_points=num_points,
            initial_surface_coverages=prepared_run.initial_state.surface_coverages,
            total_pressure_bar=total_p,
        )
    elif contract.reactor_mode == "mass_transfer" and contract.reactor_type == "cstr":
        cstr = ContinuousStirredTankReactor(prepared_run.model, site_loading_mol=loading)
        profile = cstr.solve_with_mass_transfer(
            feed_molar_flows=cast(Any, contract.feed_molar_flows),
            residence_time=float(cast(Any, contract.residence_time_s)),
            mass_transfer_conductances=cast(Any, tr["mass_transfer_conductances"]),
            final_time=final_time,
            num_points=num_points,
            initial_surface_coverages=prepared_run.initial_state.surface_coverages,
            total_pressure_bar=total_p,
        )
    elif contract.reactor_mode == "axial_dispersion":
        reactor = PlugFlowReactor(prepared_run.model, site_loading_mol=loading)
        n_cells = int(cast(Any, tr.get("num_cells", num_points)))
        vel = tr.get("superficial_velocity_m_s")
        profile = reactor.solve_axial_dispersion(
            inlet_molar_flows=cast(Any, contract.inlet_molar_flows),
            length=float(cast(Any, contract.length_m)),
            peclet_number=cast(Any, tr.get("peclet_number")),
            superficial_velocity_m_s=None if vel is None else float(cast(Any, vel)),
            axial_dispersion_m2_s=cast(Any, tr.get("axial_dispersion_m2_s")),
            num_cells=n_cells,
            total_pressure_bar=total_p,
            initial_surface_coverages=prepared_run.initial_state.surface_coverages,
        )
    else:
        reactor = PlugFlowReactor(prepared_run.model, site_loading_mol=loading)
        washcoat = PorousWashcoat1D(
            model=prepared_run.model,
            radius_m=float(cast(Any, tr["radius_m"])),
            effective_diffusivities_m2_s=cast(Any, tr["effective_diffusivities_m2_s"]),
            site_concentration_mol_m3=float(cast(Any, tr["site_concentration_mol_m3"])),
            geometry=cast(Literal["slab", "cylinder", "sphere"], str(tr.get("geometry", "slab"))),
            n_cells=int(cast(Any, tr.get("washcoat_cells", 16))),
            external_mass_transfer_m_s=cast(Any, tr.get("external_mass_transfer_m_s")),
        )
        profile = reactor.solve_with_washcoat(
            inlet_molar_flows=cast(Any, contract.inlet_molar_flows),
            length=float(cast(Any, contract.length_m)),
            space_time=float(cast(Any, contract.space_time_s)),
            washcoat=washcoat,
            num_points=num_points,
            total_pressure_bar=total_p,
        )
    return (
        *_extract_reactor_profile_series(prepared_run, profile),
        _extract_1d_transport_observables(profile),
    )


def _run_batch_tpd_profile(
    prepared_run: PreparedMeanfieldRun,
    *,
    num_points: int,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    tuple[float, ...],
]:
    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.tpd_T_start_k is not None
    assert contract.tpd_T_end_k is not None
    assert contract.tpd_ramp_rate_k_per_s is not None
    loading = float(contract.site_loading_mol) if contract.site_loading_mol is not None else 1.0
    reactor = BatchReactor(prepared_run.model, site_loading_mol=loading)
    profile = reactor.run_tpd(
        initial_surface_coverages=prepared_run.initial_state.surface_coverages,
        T_start=float(contract.tpd_T_start_k),
        T_end=float(contract.tpd_T_end_k),
        ramp_rate_k_per_s=float(contract.tpd_ramp_rate_k_per_s),
        num_points=num_points,
        parameters=prepared_run.runtime_parameters,
    )
    if not isinstance(profile, ReactorProfileWithTemperature):
        raise TypeError("batch TPD profile must return ReactorProfileWithTemperature")
    coordinate_values, surface_coverages = _reactor_profile_coverage_series(prepared_run, profile)
    gas_mole_fractions: dict[str, tuple[float, ...]] = {}
    gas_temperatures = tuple(float(value) for value in profile.temperatures.tolist())
    return coordinate_values, surface_coverages, gas_mole_fractions, gas_temperatures


def _run_pfr_nonadiabatic_profile(
    prepared_run: PreparedMeanfieldRun,
    *,
    num_points: int,
) -> tuple[
    tuple[float, ...],
    dict[str, tuple[float, ...]],
    dict[str, tuple[float, ...]],
    tuple[float, ...],
]:
    contract = prepared_run.reactor_contract
    assert contract is not None
    assert contract.inlet_molar_flows is not None
    assert contract.length_m is not None
    assert contract.space_time_s is not None
    assert contract.reaction_enthalpies_ev is not None
    assert contract.heat_capacity_j_per_mol_k is not None
    assert contract.molar_density_mol_per_m3 is not None
    assert contract.site_loading_mol is not None

    reactor = PlugFlowReactor(prepared_run.model, site_loading_mol=float(contract.site_loading_mol))
    profile = reactor.solve_nonadiabatic(
        inlet_molar_flows=contract.inlet_molar_flows,
        length=float(contract.length_m),
        space_time=float(contract.space_time_s),
        reaction_enthalpies=contract.reaction_enthalpies_ev,
        heat_capacity_j_per_mol_k=float(contract.heat_capacity_j_per_mol_k),
        molar_density_mol_per_m3=float(contract.molar_density_mol_per_m3),
        heat_transfer_coefficient=float(contract.heat_transfer_coefficient_w_m2_k or 0.0),
        wall_temperature=contract.wall_temperature_k,
        num_points=num_points,
        initial_surface_coverages=prepared_run.initial_state.surface_coverages,
    )
    if not isinstance(profile, ReactorProfileWithTemperature):
        raise TypeError("nonadiabatic PFR profile must return ReactorProfileWithTemperature")
    coordinate_values, surface_coverages = _reactor_profile_coverage_series(prepared_run, profile)
    gas_mole_fractions = _gas_fractions_from_molar_rows(profile.molar_flows, profile.gas_species)
    gas_temperatures = tuple(float(value) for value in profile.temperatures.tolist())
    return coordinate_values, surface_coverages, gas_mole_fractions, gas_temperatures


def _gas_partial_pressures_history(
    prepared_run: PreparedMeanfieldRun,
    profile: Any,
) -> Any:
    if profile.molar_amounts is None:
        return prepared_run.model.gas_partial_pressures[None, :]
    amounts = profile.molar_amounts
    contract = prepared_run.reactor_contract
    if contract is not None and contract.volume_m3 is not None and contract.volume_m3 > 0.0:
        return (
            amounts.clip(min=0.0)
            * (GAS_CONSTANT_J * float(prepared_run.model.temperature) / float(contract.volume_m3))
            / 1.0e5
        )
    total = amounts.sum(axis=1, keepdims=True)
    safe_total = total.clip(min=1.0e-30)
    return (amounts.clip(min=0.0) / safe_total) * float(prepared_run.model.pressure_bar)


def _capability_snapshot(prepared_run: PreparedMeanfieldRun) -> dict[str, object]:
    reactor_contract = prepared_run.reactor_contract
    snapshot: dict[str, object] = {
        "family": prepared_run.metadata.solver_family.value,
        "mode": prepared_run.metadata.mode.value,
        "runtime_contract": "meanfield",
        "uses_electrochem": bool(prepared_run.metadata.uses_electrochem),
    }
    if reactor_contract is not None:
        snapshot["reactor_contract"] = {
            "reactor_type": reactor_contract.reactor_type,
            "reactor_mode": reactor_contract.reactor_mode,
            "bounded_first_class": reactor_contract.reactor_mode
            in {
                "isothermal",
                "tpd",
                "nonadiabatic",
                "mass_transfer",
                "axial_dispersion",
                "washcoat_1d",
            }
            and reactor_contract.reactor_type in {"batch", "cstr", "pfr"},
        }
    return snapshot


def _build_failure_info(
    exc: Exception,
    *,
    stage: str,
    status_code: str,
    remediation_hint: str,
) -> FailureInfo:
    return FailureInfo(
        error_type=type(exc).__name__,
        message=str(exc),
        status_code=status_code,
        failure_stage=stage,
        remediation_hint=remediation_hint,
    )


def _net_rates_history(
    prepared_run: PreparedMeanfieldRun, *, profile: Any, gas_partial_pressures: Any
) -> dict[str, list[float]]:
    model = prepared_run.model
    reaction_labels = tuple(model.network.reaction_labels)
    net_rates: dict[str, list[float]] = {label: [] for label in reaction_labels}
    adsorbate_indices = tuple(model.adsorbate_indices)
    for index in range(profile.surface_coverages.shape[0]):
        full_coverages = profile.surface_coverages[index]
        theta_ads = full_coverages[jnp.asarray(adsorbate_indices)]
        rates = model.net_rates_array(
            theta_ads,
            parameters=prepared_run.runtime_parameters,
            gas_partial_pressures=gas_partial_pressures[index],
        )
        for label, value in zip(reaction_labels, rates.tolist(), strict=False):
            net_rates[label].append(float(value))
    return net_rates


def _gas_mole_fraction_history(profile: Any) -> dict[str, tuple[float, ...]]:
    if profile.molar_amounts is None:
        return {}

    clipped_amounts = profile.molar_amounts.clip(min=0.0)
    totals = clipped_amounts.sum(axis=1, keepdims=True).clip(min=1.0e-30)
    mole_fractions = clipped_amounts / totals
    return {
        species: tuple(float(value) for value in mole_fractions[:, column_index].tolist())
        for column_index, species in enumerate(profile.gas_species)
    }
