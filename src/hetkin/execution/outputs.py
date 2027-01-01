#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Execution-result adapters into canonical output schema objects.

This module is intentionally one-way:

- execution produces benchmark-friendly runtime results
- output adapters project those results into ``hetkin.schema.outputs``

The execution layer itself must not depend on canonical output details during
solver orchestration.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from hetkin.schema import (
    SCHEMA_VERSION,
    KMCSteadyStateResult,
    KMCTrajectoryFrame,
    KMCTrajectoryResult,
    PolarizationCurveResult,
    ReactorProfileResult,
    RunMetadata,
    SteadyStateResult,
    TransientResult,
)

from .errors import ExecutionOutputAdapterError
from .types import (
    ExecutionResult,
    ExecutionStatus,
    LatticeSteadyStateResult,
    LatticeTrajectoryResult,
    MeanfieldPolarizationResult,
    MeanfieldReactorNetworkResult,
    MeanfieldReactorProfileResult,
    MeanfieldSteadyStateResult,
    MeanfieldTransientResult,
)

CanonicalOutput = (
    SteadyStateResult
    | TransientResult
    | ReactorProfileResult
    | PolarizationCurveResult
    | KMCSteadyStateResult
    | KMCTrajectoryResult
)


def to_canonical_output(
    result: ExecutionResult,
    *,
    schema_version: str = SCHEMA_VERSION,
    package_version: str | None = None,
    provenance: dict[str, str] | None = None,
    extra_metadata: dict[str, object] | None = None,
) -> CanonicalOutput:
    """Project an execution result into the canonical output schema.

    Failed executions are rejected instead of being coerced into partial schema
    objects. Non-converged mean-field steady states are still representable as
    canonical outputs with ``converged=False``.
    """

    if result.status is ExecutionStatus.FAILED:
        message = result.failure.message if result.failure is not None else "execution failed"
        raise ExecutionOutputAdapterError(
            f"cannot adapt failed execution result to canonical outputs: {message}"
        )

    metadata = _build_run_metadata(
        result,
        schema_version=schema_version,
        package_version=package_version,
        provenance=provenance,
        extra_metadata=extra_metadata,
    )

    if isinstance(result, MeanfieldSteadyStateResult):
        steady_observables = result.observables
        if steady_observables is None:
            raise ExecutionOutputAdapterError(
                "meanfield steady-state result is missing observables and cannot be adapted"
            )
        return SteadyStateResult(
            metadata=metadata,
            converged=bool(result.converged),
            surface_coverages=dict(steady_observables.surface_coverages),
            net_rates=dict(steady_observables.net_rates),
            residual_norm=result.diagnostics.residual_norm,
            iterations=(
                0 if result.diagnostics.iterations is None else int(result.diagnostics.iterations)
            ),
        )

    if isinstance(result, MeanfieldTransientResult):
        transient_observables = result.observables
        if transient_observables is None:
            raise ExecutionOutputAdapterError(
                "meanfield transient result is missing observables and cannot be adapted"
            )
        return TransientResult(
            metadata=metadata,
            times_s=transient_observables.times_s,
            surface_coverages=dict(transient_observables.surface_coverages),
            net_rates=dict(transient_observables.net_rates),
        )

    if isinstance(result, MeanfieldReactorProfileResult):
        reactor_observables = result.observables
        if reactor_observables is None:
            raise ExecutionOutputAdapterError(
                "meanfield reactor-profile result is missing observables and cannot be adapted"
            )
        ma = reactor_observables.molar_amounts
        mf = reactor_observables.molar_flows
        return ReactorProfileResult(
            metadata=metadata,
            coordinate_name=reactor_observables.coordinate_name,
            coordinate_values=reactor_observables.coordinate_values,
            surface_coverages=dict(reactor_observables.surface_coverages),
            gas_mole_fractions=dict(reactor_observables.gas_mole_fractions),
            reactor_type=reactor_observables.reactor_type,
            reactor_mode=reactor_observables.reactor_mode,
            site_loading_mol=reactor_observables.site_loading_mol,
            molar_amounts=dict(ma) if ma is not None else {},
            molar_flows=dict(mf) if mf is not None else {},
            gas_temperatures_k=reactor_observables.gas_temperatures_k,
            bulk_pressures_bar=(
                dict(reactor_observables.bulk_pressures_bar)
                if reactor_observables.bulk_pressures_bar is not None
                else {}
            ),
            surface_pressures_bar=(
                dict(reactor_observables.surface_pressures_bar)
                if reactor_observables.surface_pressures_bar is not None
                else {}
            ),
            carberry_numbers=(
                dict(reactor_observables.carberry_numbers)
                if reactor_observables.carberry_numbers is not None
                else {}
            ),
            effectiveness_factors=(
                dict(reactor_observables.effectiveness_factors)
                if reactor_observables.effectiveness_factors is not None
                else {}
            ),
            peclet_numbers=(
                dict(reactor_observables.peclet_numbers)
                if reactor_observables.peclet_numbers is not None
                else {}
            ),
            washcoat_radius_m=reactor_observables.washcoat_radius_m,
            washcoat_radial_pressures_bar=(
                dict(reactor_observables.washcoat_radial_pressures_bar)
                if reactor_observables.washcoat_radial_pressures_bar is not None
                else {}
            ),
        )

    if isinstance(result, MeanfieldReactorNetworkResult):
        network_observables = result.observables
        if network_observables is None or not network_observables.nodes:
            raise ExecutionOutputAdapterError(
                "meanfield reactor-network result is missing observables and cannot be adapted"
            )
        last_node_id, last_node = next(reversed(network_observables.nodes.items()))
        network_metadata = dataclasses.replace(
            metadata,
            metadata={
                **metadata.metadata,
                "reactor_network_primary_node": last_node_id,
                "reactor_network_nodes": {
                    node_id: {
                        "reactor_type": node_obs.reactor_type,
                        "surface_coverages": {
                            k: list(v) for k, v in node_obs.surface_coverages.items()
                        },
                        "gas_mole_fractions": {
                            k: list(v) for k, v in node_obs.gas_mole_fractions.items()
                        },
                        **(
                            {
                                "molar_amounts": {
                                    k: list(v) for k, v in node_obs.molar_amounts.items()
                                }
                            }
                            if node_obs.molar_amounts is not None
                            else {}
                        ),
                        **(
                            {"molar_flows": {k: list(v) for k, v in node_obs.molar_flows.items()}}
                            if node_obs.molar_flows is not None
                            else {}
                        ),
                        **(
                            {"gas_temperatures_k": list(node_obs.gas_temperatures_k)}
                            if node_obs.gas_temperatures_k is not None
                            else {}
                        ),
                    }
                    for node_id, node_obs in network_observables.nodes.items()
                },
            },
        )
        return ReactorProfileResult(
            metadata=network_metadata,
            coordinate_name="time_s",
            coordinate_values=network_observables.times_s,
            surface_coverages=dict(last_node.surface_coverages),
            gas_mole_fractions=dict(last_node.gas_mole_fractions),
            reactor_type="reactor_network",
            reactor_mode="network",
            molar_amounts=(
                dict(last_node.molar_amounts) if last_node.molar_amounts is not None else {}
            ),
            molar_flows=dict(last_node.molar_flows) if last_node.molar_flows is not None else {},
            gas_temperatures_k=last_node.gas_temperatures_k,
        )

    if isinstance(result, MeanfieldPolarizationResult):
        pol_obs = result.observables
        if pol_obs is None:
            raise ExecutionOutputAdapterError(
                "meanfield polarization result is missing observables and cannot be adapted"
            )
        return PolarizationCurveResult(
            metadata=metadata,
            potentials_V=pol_obs.potentials_V,
            current_densities_A_per_cm2=pol_obs.current_densities_A_per_cm2,
            coverages=dict(pol_obs.coverages),
            temperature_K=pol_obs.temperature_K,
            pH=pol_obs.pH,
            tafel_fit=pol_obs.tafel_fit,
        )

    if isinstance(result, LatticeSteadyStateResult):
        kmc_observables = result.observables
        if kmc_observables is None:
            raise ExecutionOutputAdapterError(
                "lattice steady-state result is missing observables and cannot be adapted"
            )
        return KMCSteadyStateResult(
            metadata=metadata,
            converged=bool(result.converged),
            warmup_events=kmc_observables.warmup_events,
            warmup_time_s=kmc_observables.warmup_time_s,
            production_events=kmc_observables.production_events,
            production_time_s=kmc_observables.production_time_s,
            total_time_s=kmc_observables.total_time_s,
            mean_coverages=dict(kmc_observables.mean_coverages),
            process_tofs=dict(kmc_observables.process_tofs),
        )

    if isinstance(result, LatticeTrajectoryResult):
        trajectory_observables = result.observables
        if trajectory_observables is None:
            raise ExecutionOutputAdapterError(
                "lattice trajectory result is missing observables and cannot be adapted"
            )
        frames = tuple(
            KMCTrajectoryFrame(
                step=step,
                time_s=time_s,
                coverages={
                    species: float(series[index])
                    for species, series in trajectory_observables.coverages.items()
                },
                metadata={
                    "frame_index": index,
                },
            )
            for index, (step, time_s) in enumerate(
                zip(
                    trajectory_observables.sample_steps, trajectory_observables.times_s, strict=True
                )
            )
        )
        return KMCTrajectoryResult(
            metadata=metadata,
            frames=frames,
            final_event_counts={},
        )

    raise ExecutionOutputAdapterError(
        f"unsupported execution result type for canonical output adaptation: {type(result).__name__}"
    )


def _build_run_metadata(
    result: ExecutionResult,
    *,
    schema_version: str,
    package_version: str | None,
    provenance: dict[str, str] | None,
    extra_metadata: dict[str, object] | None,
) -> RunMetadata:
    metadata: dict[str, object] = {
        "execution_status": result.status.value,
        "runtime_options": dict(result.metadata.runtime_options),
        "diagnostics": _diagnostics_payload(result),
    }
    if result.metadata.solver_label is not None:
        metadata["solver_label"] = result.metadata.solver_label
    if result.metadata.uses_electrochem is not None:
        metadata["uses_electrochem"] = result.metadata.uses_electrochem
    if result.artifacts:
        metadata["artifacts"] = [
            {
                "kind": artifact.kind,
                "path": artifact.path,
                "format": artifact.format,
                "description": artifact.description,
            }
            for artifact in result.artifacts
        ]
    if extra_metadata:
        metadata.update(extra_metadata)
    return RunMetadata(
        problem_name=result.metadata.problem_name,
        solver_family=result.metadata.solver_family,
        solve_mode=result.metadata.mode,
        schema_version=schema_version,
        package_version=package_version,
        run_label=result.metadata.run_label,
        random_seed=result.metadata.random_seed,
        provenance={} if provenance is None else dict(provenance),
        metadata=metadata,
    )


def _diagnostics_payload(result: ExecutionResult) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    diagnostics = result.diagnostics
    if diagnostics.iterations is not None:
        payload["iterations"] = diagnostics.iterations
    if diagnostics.residual_norm is not None:
        payload["residual_norm"] = diagnostics.residual_norm
    if diagnostics.dynamically_stable is not None:
        payload["dynamically_stable"] = diagnostics.dynamically_stable
    if diagnostics.leading_jacobian_eigenvalue is not None:
        payload["leading_jacobian_eigenvalue"] = diagnostics.leading_jacobian_eigenvalue
    if diagnostics.jacobian_condition_number is not None:
        payload["jacobian_condition_number"] = diagnostics.jacobian_condition_number
    if diagnostics.jacobian_rank is not None:
        payload["jacobian_rank"] = diagnostics.jacobian_rank
    if diagnostics.final_time_s is not None:
        payload["final_time_s"] = diagnostics.final_time_s
    if diagnostics.sample_count is not None:
        payload["sample_count"] = diagnostics.sample_count
    if diagnostics.sample_steps:
        payload["sample_steps"] = list(diagnostics.sample_steps)
    if diagnostics.wall_time_s is not None:
        payload["wall_time_s"] = diagnostics.wall_time_s
    if diagnostics.notes:
        payload["notes"] = list(diagnostics.notes)
    if diagnostics.capability_snapshot:
        payload["capability_snapshot"] = dict(diagnostics.capability_snapshot)
    if result.failure is not None:
        payload["failure"] = {
            "error_type": result.failure.error_type,
            "message": result.failure.message,
            "recoverable": result.failure.recoverable,
        }
        if result.failure.status_code is not None:
            payload["failure"]["status_code"] = result.failure.status_code
        if result.failure.failure_stage is not None:
            payload["failure"]["failure_stage"] = result.failure.failure_stage
        if result.failure.remediation_hint is not None:
            payload["failure"]["remediation_hint"] = result.failure.remediation_hint
    return payload
