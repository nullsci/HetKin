#!/usr/bin/env python3
"""
Assembled reactor-network solver (experimental).

Cantera-style ReactorNet absorption: an arbitrary graph whose nodes are
reactors (CSTR / PFR / batch) and whose edges are flow devices
(mass flow controller, valve, wall, reservoir).  Recirculation loops are
ordinary cycles in the graph and need no special handling: the assembled
system is one coupled ODE integrated in time with diffrax.

Model notes
-----------
- A CSTR node holds *gas moles* (constant-volume ideal gas when
  ``volume_m3`` is given, mole-fraction/total-pressure mode otherwise).  The
  holdup magnitude sets the effective residence time, so the node initial
  holdup is scaled by ``residence_time_s`` when available.
- A PFR node is integrated as an internal chain of ``pfr_segments`` CSTR
  segments (the chain-of-CSTR / pfr_0d approximation); segment equations are
  evaluated with ``jax.vmap``.
- ``energy_enabled`` on a node appends a temperature state with an energy
  balance (reaction heat + wall devices).  With zero reaction enthalpies and
  no walls the energy equation degenerates exactly to isothermal behaviour.
- The graph topology is fixed at assembly time; connectivity is baked into a
  single RHS whose outer Diffrax solve is jitted and cached ("compile once")
  by model content, graph definition, and integration window. Thermokinetic
  parameter arrays remain dynamic JIT arguments, so parameter sweeps reuse
  the same topology kernel. No runtime data-dependent routing is jitted.
  Device flow equations are jitted individually.

Capability level: experimental.  This module makes no parity claim against
Cantera: it covers the p0 core (CSTR + PFR-as-chain + valves + recycle) with
documented simplifications (no pressure-hold-up coupling, no inflow-enthalpy
advection in the energy balance).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, field, is_dataclass
import math
from typing import Any, cast

import diffrax
import jax
import jax.numpy as jnp

from hetkin.core import ThermoKineticParameters
from hetkin.core.units import EV_TO_J_PER_MOL, GAS_CONSTANT_J
from hetkin.meanfield.energy_balance import energy_source_term
from hetkin.meanfield.model import MicrokineticModel
from hetkin.schema.reactor import (
    FlowDevice,
    FlowDeviceType,
    ReactorNetworkDef,
    ReactorNode,
    ReactorNodeType,
)

_EPS = 1.0e-12
_EV_TO_J_PER_MOL = EV_TO_J_PER_MOL
_R_GAS_J_PER_MOL_K = GAS_CONSTANT_J


def _coerce_float(value: Any, *, field_name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a finite real number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be a finite real number")
    return converted


def _coerce_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer")
    try:
        numeric = float(value)
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be an integer") from exc
    if not math.isfinite(numeric) or numeric != converted:
        raise ValueError(f"{field_name} must be an integer")
    return converted


# ---------------------------------------------------------------------------
# Jitted per-device flow equations.
# ---------------------------------------------------------------------------


@jax.jit
def _reservoir_flow(total_rate: jax.Array, x_dev: jax.Array) -> jax.Array:
    """Constant composition/rate source: F = Q * x."""
    return total_rate * x_dev


@jax.jit
def _mfc_flow(total_rate: jax.Array, x_up: jax.Array) -> jax.Array:
    """Mass flow controller: F = Q * x_up (source composition at runtime)."""
    return total_rate * x_up


@jax.jit
def _split_valve_flow(total_rate: jax.Array, x_up: jax.Array) -> jax.Array:
    """Split valve: fixed fraction of the upstream node's device outflow."""
    return total_rate * x_up


@jax.jit
def _conductance_valve_flow(
    conductance: jax.Array,
    p_up: jax.Array,
    p_down: jax.Array,
    x_up: jax.Array,
) -> jax.Array:
    """Pressure-driven check valve: F = Cv * max(p_up - p_down, 0) * x_up."""
    return conductance * jnp.maximum(p_up - p_down, 0.0) * x_up


def _mole_fractions(amounts: jax.Array) -> jax.Array:
    """Composition with vanishing flows when amounts vanish.

    Clipping at zero (not ``_EPS``) keeps the device flow through a depleted
    node exactly zero so holdups cannot be driven negative.
    """
    clipped = jnp.maximum(amounts, 0.0)
    return clipped / jnp.maximum(jnp.sum(clipped), _EPS)


def _pack_gas_values(
    gas_species: Sequence[str],
    values: Mapping[str, float] | Sequence[float] | jax.Array | None,
    *,
    default: float = 0.0,
) -> jax.Array:
    if values is None:
        return jnp.full((len(gas_species),), default, dtype=float)
    if isinstance(values, Mapping):
        return jnp.asarray(
            [
                _coerce_float(values.get(name, default), field_name=f"gas value {name}")
                for name in gas_species
            ],
            dtype=float,
        )
    return jnp.asarray(values, dtype=float)


def _partial_pressures_bar(
    amounts: jax.Array,
    *,
    temperature_k: float | jax.Array,
    total_pressure_bar: float,
    volume_m3: float | None,
) -> jax.Array:
    clipped = jnp.maximum(amounts, 0.0)
    if volume_m3 is not None and volume_m3 > 0.0:
        volume = _coerce_float(volume_m3, field_name="reactor volume_m3")
        return clipped * (_R_GAS_J_PER_MOL_K * temperature_k / volume) / 1.0e5
    total_pressure = _coerce_float(total_pressure_bar, field_name="total_pressure_bar")
    return _mole_fractions(clipped) * total_pressure


# ---------------------------------------------------------------------------
# Assembly-time bookkeeping.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _NodeLayout:
    """Static per-node state layout inside the global ODE vector."""

    node: ReactorNode
    offset: int
    width: int
    n_ads: int
    n_gas: int
    n_segments: int
    has_temperature: bool
    temperature_offset: int  # relative to node slice start; -1 when absent
    loading: float
    segment_tau_s: float  # PFR: space_time / segments; else 0.0
    m_cp_j_per_k: float
    dh_j_per_mol: jax.Array  # reaction enthalpies in J/mol (aligned to labels)
    inlet_rate: float  # assembly-time total fixed inflow rate (mol/s)
    wall_terms: tuple[tuple[float, float], ...]  # (hA [W/K], T_wall [K])


@dataclass(frozen=True, slots=True)
class _DeviceLayout:
    """Static per-device wiring inside the assembled RHS."""

    flow_kind: str  # "reservoir" | "mfc" | "split_valve" | "conductance_valve" | "wall"
    inflow_index: int  # downstream node index
    outflow_index: int  # upstream node index; -1 for fixed-composition sources
    fixed_rate: float  # mol/s for reservoir / mfc / split valve
    fixed_composition: jax.Array  # fixed x vector when outflow_index == -1
    conductance: float  # mol/(s*bar) for conductance valves
    h_coeff: float  # W/K for walls
    wall_temperature: float  # K for walls


@dataclass(frozen=True, slots=True)
class _AssembledNetwork:
    node_layouts: tuple[_NodeLayout, ...]
    device_layouts: tuple[_DeviceLayout, ...]
    n_state: int
    rhs: Any
    x_model: jax.Array
    solve_jit_cache: dict[tuple[float, int, float, float], Any] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )


@dataclass(slots=True)
class NodeSolution:
    """Per-node time-resolved observables from a network solve."""

    node_type: str
    surface_coverages: jax.Array  # (n_times, n_full_species)
    surface_species: tuple[str, ...]
    gas_species: tuple[str, ...]
    molar_flows: jax.Array | None  # (n_times, n_gas) — PFR nodes
    molar_amounts: jax.Array | None  # (n_times, n_gas) — CSTR / batch nodes
    gas_temperatures_k: jax.Array | None


@dataclass(slots=True)
class NetworkSolution:
    """Time-resolved solution of one reactor network."""

    times: jax.Array
    nodes: dict[str, NodeSolution]
    final_state: jax.Array


# ---------------------------------------------------------------------------
# Graph assembly (connectivity is decided here, at construction time).
# ---------------------------------------------------------------------------


def _model_content_signature(model: MicrokineticModel) -> tuple[object, ...]:
    """Hashable fingerprint of everything that affects rate evaluation."""
    return (
        _coerce_float(model.temperature, field_name="model.temperature"),
        _coerce_float(model.pressure_bar, field_name="model.pressure_bar"),
        tuple(model.gas_species),
        tuple(
            sorted(
                (
                    name,
                    _coerce_float(value, field_name=f"model.gas_composition[{name!r}]"),
                )
                for name, value in model.gas_composition.items()
            )
        ),
        tuple(
            sorted(
                (
                    name,
                    type(thermo_model).__name__,
                    astuple(thermo_model) if is_dataclass(thermo_model) else repr(thermo_model),
                )
                for name, thermo_model in model.thermo_models.items()
            )
        ),
        _coerce_int(model.n_adsorbates, field_name="model.n_adsorbates"),
        tuple(
            _coerce_int(idx, field_name="model.adsorbate_indices")
            for idx in model.adsorbate_indices
        ),
        tuple(
            _coerce_int(idx, field_name="model.network.gas_indices")
            for idx in model.network.gas_indices
        ),
        tuple(
            _coerce_int(idx, field_name="model.network.surface_indices")
            for idx in model.network.surface_indices
        ),
        tuple(model.network.species_names),
        tuple(model.network.reaction_labels),
        tuple(tuple(row) for row in model.network.stoichiometric_matrix.tolist()),
        tuple(tuple(row) for row in model.network.reactant_matrix.tolist()),
        tuple(tuple(row) for row in model.network.product_matrix.tolist()),
        tuple(cast(jax.Array, model.network.reversible_mask).tolist()),
    )


def _network_spec(network_def: ReactorNetworkDef) -> tuple[object, ...]:
    """Hashable canonical form of a network definition."""

    def node_spec(node: ReactorNode) -> tuple[object, ...]:
        return (
            node.id,
            node.node_type.value,
            node.volume_m3,
            node.residence_time_s,
            node.space_time_s,
            node.pfr_segments,
            node.length_m,
            node.site_loading_mol,
            node.energy_enabled,
            node.total_heat_capacity_j_per_k,
            tuple(sorted(node.reaction_enthalpies_ev.items())),
            tuple(sorted(node.initial_gas_moles.items())),
            tuple(sorted(node.initial_surface_coverages.items())),
            node.temperature_k,
        )

    def device_spec(device: FlowDevice) -> tuple[object, ...]:
        return (
            device.id,
            device.device_type.value,
            device.upstream,
            device.downstream,
            device.total_flow_rate_mol_s,
            device.mass_flow_rate_mol_s,
            tuple(sorted(device.mole_fractions.items())),
            device.split_fraction,
            device.valve_conductance,
            device.heat_transfer_coefficient_w_m2_k,
            device.heat_transfer_area_m2,
            device.wall_temperature_k,
        )

    return (
        tuple(node_spec(node) for node in network_def.nodes),
        tuple(device_spec(device) for device in network_def.devices),
        network_def.final_time_s,
        network_def.time_points,
        network_def.rtol,
        network_def.atol,
    )


_ASSEMBLY_CACHE: dict[tuple[object, ...], _AssembledNetwork] = {}
_ASSEMBLY_CACHE_ORDER: list[tuple[object, ...]] = []
_MAX_CACHED_ASSEMBLIES = 32


def _assemble_network(
    model: MicrokineticModel,
    network_def: ReactorNetworkDef,
    parameters: ThermoKineticParameters | None,
) -> _AssembledNetwork:
    """Return the topology-assembled network and its shared solve cache.

    Thermokinetic arrays are deliberately excluded from the key and passed as
    dynamic JIT arguments by :meth:`ReactorNetwork.solve`. Content-identical
    models and graph definitions therefore share one topology kernel across
    parameter sweeps.
    """
    parameter_mode: tuple[object, ...] = ("model_default",) if parameters is None else ("dynamic",)
    key = (
        _model_content_signature(model),
        _network_spec(network_def),
        parameter_mode,
    )
    cached = _ASSEMBLY_CACHE.get(key)
    if cached is not None:
        return cached
    assembled = _build_assembled(model, network_def)
    if len(_ASSEMBLY_CACHE) >= _MAX_CACHED_ASSEMBLIES:
        oldest = _ASSEMBLY_CACHE_ORDER.pop(0)
        _ASSEMBLY_CACHE.pop(oldest, None)
    _ASSEMBLY_CACHE[key] = assembled
    _ASSEMBLY_CACHE_ORDER.append(key)
    return assembled


def _validate_node_species_refs(
    network_def: ReactorNetworkDef,
    gas_species: Sequence[str],
    surface_species: set[str],
    adsorbate_names: set[str],
) -> None:
    gas_set = set(gas_species)
    for node in network_def.nodes:
        unknown_initial = [key for key in node.initial_gas_moles if key not in gas_set]
        if unknown_initial:
            raise ValueError(
                f"reactor node {node.id!r} initial_gas_moles references unknown gas "
                f"species: {sorted(unknown_initial)}"
            )
        unknown_coverage = [
            key for key in node.initial_surface_coverages if key not in surface_species
        ]
        if unknown_coverage:
            raise ValueError(
                f"reactor node {node.id!r} initial_surface_coverages references unknown "
                f"species: {sorted(unknown_coverage)}"
            )
        non_adsorbate = [
            key
            for key in node.initial_surface_coverages
            if key not in adsorbate_names and key in surface_species
        ]
        if non_adsorbate:
            raise ValueError(
                f"reactor node {node.id!r} initial_surface_coverages references "
                f"non-adsorbate surface species: {sorted(non_adsorbate)}"
            )


def _node_enthalpies_j_per_mol(
    node: ReactorNode,
    reaction_labels: Sequence[str],
) -> jax.Array:
    unknown = [key for key in node.reaction_enthalpies_ev if key not in reaction_labels]
    if unknown:
        raise ValueError(
            f"reactor node {node.id!r} reaction_enthalpies_ev references unknown "
            f"reaction(s): {sorted(unknown)}"
        )
    values = [
        _coerce_float(
            node.reaction_enthalpies_ev.get(label, 0.0),
            field_name=f"reactor node {node.id} reaction enthalpy {label}",
        )
        for label in reaction_labels
    ]
    return jnp.asarray(values, dtype=float) * _EV_TO_J_PER_MOL


def _build_assembled(
    model: MicrokineticModel,
    network_def: ReactorNetworkDef,
) -> _AssembledNetwork:
    gas_species = tuple(model.gas_species)
    reaction_labels = tuple(model.network.reaction_labels)
    surface_species = {model.network.species_names[idx] for idx in model.network.surface_indices}
    adsorbate_names = {model.network.species_names[idx] for idx in model.adsorbate_indices}
    _validate_node_species_refs(network_def, gas_species, surface_species, adsorbate_names)

    layouts: list[_NodeLayout] = []
    offset = 0
    n_ads = _coerce_int(model.n_adsorbates, field_name="model.n_adsorbates")
    n_gas = len(gas_species)
    for node in network_def.nodes:
        if node.node_type is ReactorNodeType.PFR:
            n_segments = _coerce_int(
                node.pfr_segments, field_name=f"reactor node {node.id} pfr_segments"
            )
            width = n_segments * (n_ads + n_gas) + (1 if node.energy_enabled else 0)
            segment_tau = (
                _coerce_float(
                    node.space_time_s,
                    field_name=f"reactor node {node.id} space_time_s",
                )
                if node.space_time_s is not None
                else 1.0
            ) / n_segments
        else:
            n_segments = 1
            width = n_ads + n_gas + (1 if node.energy_enabled else 0)
            segment_tau = 0.0
        temperature_offset = n_segments * (n_ads + n_gas) if node.energy_enabled else -1
        # Wall heat exchange is h [W m^-2 K^-1] * A [m^2] = hA [W/K].
        wall_terms: list[tuple[float, float]] = []
        for device in network_def.devices:
            if device.device_type is FlowDeviceType.WALL and device.upstream == node.id:
                h_coeff_w_m2_k = _coerce_float(
                    device.heat_transfer_coefficient_w_m2_k or 0.0,
                    field_name=f"wall {device.id} heat transfer coefficient",
                )
                area_m2 = _coerce_float(
                    device.heat_transfer_area_m2,
                    field_name=f"wall {device.id} heat transfer area",
                )
                wall_terms.append(
                    (
                        h_coeff_w_m2_k * area_m2,
                        _coerce_float(
                            device.wall_temperature_k or model.temperature,
                            field_name=f"wall {device.id} temperature",
                        ),
                    )
                )
        layouts.append(
            _NodeLayout(
                node=node,
                offset=offset,
                width=width,
                n_ads=n_ads,
                n_gas=n_gas,
                n_segments=n_segments,
                has_temperature=node.energy_enabled,
                temperature_offset=temperature_offset,
                loading=_coerce_float(
                    node.site_loading_mol,
                    field_name=f"reactor node {node.id} site_loading_mol",
                ),
                segment_tau_s=segment_tau,
                m_cp_j_per_k=_coerce_float(
                    node.total_heat_capacity_j_per_k or 1.0,
                    field_name=f"reactor node {node.id} total_heat_capacity_j_per_k",
                ),
                dh_j_per_mol=_node_enthalpies_j_per_mol(node, reaction_labels),
                inlet_rate=0.0,
                wall_terms=tuple(wall_terms),
            )
        )
        offset += width
    n_state = offset

    # Split-valve basis per node: T_up = sum(fixed out) / (1 - sum(split
    # fractions)).  Conductance valves are state-dependent and excluded from
    # this basis (documented p0 simplification).
    fixed_out_by_node: dict[int, float] = {index: 0.0 for index in range(len(layouts))}
    split_by_node: dict[int, float] = {index: 0.0 for index in range(len(layouts))}
    device_layouts: list[_DeviceLayout] = []
    for device in network_def.devices:
        if device.device_type is FlowDeviceType.WALL:
            node_index = next(
                index for index, layout in enumerate(layouts) if layout.node.id == device.upstream
            )
            # h [W m^-2 K^-1] * A [m^2] -> W/K for the node energy balance.
            device_layouts.append(
                _DeviceLayout(
                    flow_kind="wall",
                    inflow_index=node_index,
                    outflow_index=node_index,
                    fixed_rate=0.0,
                    fixed_composition=jnp.zeros((n_gas,), dtype=float),
                    conductance=0.0,
                    h_coeff=_coerce_float(
                        device.heat_transfer_coefficient_w_m2_k or 0.0,
                        field_name=f"wall {device.id} heat transfer coefficient",
                    )
                    * _coerce_float(
                        device.heat_transfer_area_m2,
                        field_name=f"wall {device.id} heat transfer area",
                    ),
                    wall_temperature=_coerce_float(
                        device.wall_temperature_k or model.temperature,
                        field_name=f"wall {device.id} temperature",
                    ),
                )
            )
            continue
        # ``downstream=None`` marks a sink (vent) device: it draws flow out
        # of ``upstream`` but delivers nothing.
        inflow_index = -1
        if device.downstream is not None:
            inflow_index = next(
                index for index, layout in enumerate(layouts) if layout.node.id == device.downstream
            )
        outflow_index = -1
        fixed_rate = 0.0
        fixed_composition = jnp.zeros((n_gas,), dtype=float)
        conductance = 0.0
        if device.device_type is FlowDeviceType.RESERVOIR:
            fixed_rate = _coerce_float(
                device.total_flow_rate_mol_s or 0.0,
                field_name=f"reservoir {device.id} total_flow_rate_mol_s",
            )
            fixed_composition = _pack_gas_values(gas_species, device.mole_fractions)
        elif device.device_type is FlowDeviceType.MASS_FLOW_CONTROLLER:
            fixed_rate = _coerce_float(
                device.mass_flow_rate_mol_s or 0.0,
                field_name=f"mass-flow controller {device.id} mass_flow_rate_mol_s",
            )
            if device.upstream is None:
                fixed_composition = _pack_gas_values(gas_species, device.mole_fractions)
            else:
                outflow_index = next(
                    index
                    for index, layout in enumerate(layouts)
                    if layout.node.id == device.upstream
                )
                fixed_out_by_node[outflow_index] += fixed_rate
        else:  # VALVE
            outflow_index = next(
                index for index, layout in enumerate(layouts) if layout.node.id == device.upstream
            )
            if device.split_fraction is not None:
                split_by_node[outflow_index] += _coerce_float(
                    device.split_fraction,
                    field_name=f"valve {device.id} split_fraction",
                )
            else:
                conductance = _coerce_float(
                    device.valve_conductance or 0.0,
                    field_name=f"valve {device.id} valve_conductance",
                )
        if device.device_type is FlowDeviceType.RESERVOIR:
            flow_kind = "reservoir"
        elif device.device_type is FlowDeviceType.MASS_FLOW_CONTROLLER:
            flow_kind = "mfc"
        elif device.split_fraction is not None:
            flow_kind = "split_valve"
        else:
            flow_kind = "conductance_valve"
        device_layouts.append(
            _DeviceLayout(
                flow_kind=flow_kind,
                inflow_index=inflow_index,
                outflow_index=outflow_index,
                fixed_rate=fixed_rate,
                fixed_composition=fixed_composition,
                conductance=conductance,
                h_coeff=0.0,
                wall_temperature=model.temperature,
            )
        )

    # Resolve split-valve rates: each split valve takes its own fraction of
    # the upstream node's total outflow basis.
    split_basis: dict[int, float] = {}
    for node_index in range(len(layouts)):
        denominator = 1.0 - split_by_node[node_index]
        if denominator <= 0.0:
            raise ValueError(
                f"split fractions on node {layouts[node_index].node.id!r} sum to >= 1.0"
            )
        split_basis[node_index] = fixed_out_by_node[node_index] / denominator
    resolved_device_layouts: list[_DeviceLayout] = []
    for device, device_layout in zip(network_def.devices, device_layouts, strict=True):
        if device_layout.flow_kind == "split_valve":
            rate = (
                _coerce_float(
                    device.split_fraction or 0.0,
                    field_name=f"valve {device.id} split_fraction",
                )
                * split_basis[device_layout.outflow_index]
            )
            resolved_device_layouts.append(
                _DeviceLayout(
                    flow_kind="split_valve",
                    inflow_index=device_layout.inflow_index,
                    outflow_index=device_layout.outflow_index,
                    fixed_rate=rate,
                    fixed_composition=device_layout.fixed_composition,
                    conductance=0.0,
                    h_coeff=0.0,
                    wall_temperature=model.temperature,
                )
            )
        else:
            resolved_device_layouts.append(device_layout)

    inlet_rates = [0.0] * len(layouts)
    for device_layout in resolved_device_layouts:
        if device_layout.inflow_index >= 0 and device_layout.flow_kind in {
            "reservoir",
            "mfc",
            "split_valve",
        }:
            inlet_rates[device_layout.inflow_index] += device_layout.fixed_rate
    node_layouts = tuple(
        _NodeLayout(
            node=layout.node,
            offset=layout.offset,
            width=layout.width,
            n_ads=layout.n_ads,
            n_gas=layout.n_gas,
            n_segments=layout.n_segments,
            has_temperature=layout.has_temperature,
            temperature_offset=layout.temperature_offset,
            loading=layout.loading,
            segment_tau_s=layout.segment_tau_s,
            m_cp_j_per_k=layout.m_cp_j_per_k,
            dh_j_per_mol=layout.dh_j_per_mol,
            inlet_rate=inlet_rates[index],
            wall_terms=layout.wall_terms,
        )
        for index, layout in enumerate(layouts)
    )

    x_model = _mole_fractions(_pack_gas_values(gas_species, model.gas_composition, default=0.0))
    rhs = _build_rhs(model, node_layouts, tuple(resolved_device_layouts), n_state)
    return _AssembledNetwork(
        node_layouts=node_layouts,
        device_layouts=tuple(resolved_device_layouts),
        n_state=n_state,
        rhs=rhs,
        x_model=x_model,
    )


# ---------------------------------------------------------------------------
# Assembled RHS (topology baked in at trace time; jitted once per graph).
# ---------------------------------------------------------------------------


def _build_rhs(
    model: MicrokineticModel,
    node_layouts: tuple[_NodeLayout, ...],
    device_layouts: tuple[_DeviceLayout, ...],
    n_state: int,
) -> Any:
    """Build the coupled network ODE RHS with connectivity baked in.

    Thermokinetic parameters are dynamic arguments of the outer-jitted solve.
    The local Diffrax term closes over that traced value while Diffrax ``args``
    remains empty, avoiding Equinox shape-placeholder reconstruction of the
    parameter dataclass.
    """

    n_gas = node_layouts[0].n_gas
    pressure_bar = _coerce_float(model.pressure_bar, field_name="model.pressure_bar")

    inflow_devices: dict[int, list[int]] = {index: [] for index in range(len(node_layouts))}
    outflow_devices: dict[int, list[int]] = {index: [] for index in range(len(node_layouts))}
    for device_index, device in enumerate(device_layouts):
        if device.flow_kind == "wall":
            continue
        if device.inflow_index >= 0:
            inflow_devices[device.inflow_index].append(device_index)
        if device.outflow_index >= 0:
            outflow_devices[device.outflow_index].append(device_index)

    def node_aggregates(
        y: jax.Array,
    ) -> list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
        """Per node: (theta (S,n_ads), gas (S,n_gas), T, p (S,n_gas), x (S,n_gas))."""
        aggregates = []
        for layout in node_layouts:
            slice_start = layout.offset
            slice_end = slice_start + layout.width
            node_state = y[slice_start:slice_end]
            n_ads = layout.n_ads
            gas_span = layout.n_segments * n_ads
            gas_end = gas_span + layout.n_segments * n_gas
            theta = jnp.reshape(node_state[:gas_span], (layout.n_segments, n_ads))
            gas = jnp.reshape(node_state[gas_span:gas_end], (layout.n_segments, n_gas))
            if layout.has_temperature:
                temperature = node_state[layout.temperature_offset]
            elif layout.node.temperature_k is not None:
                temperature = jnp.asarray(layout.node.temperature_k, dtype=float)
            else:
                temperature = jnp.asarray(model.temperature, dtype=float)
            volume = layout.node.volume_m3
            p = jax.vmap(
                lambda amounts, _temp=temperature, _vol=volume: _partial_pressures_bar(
                    amounts,
                    temperature_k=_temp,
                    total_pressure_bar=pressure_bar,
                    volume_m3=_vol,
                )
            )(gas)
            x = jax.vmap(_mole_fractions)(gas)
            aggregates.append((theta, gas, temperature, p, x))
        return aggregates

    def device_flows(
        aggregates: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]],
    ) -> list[jax.Array]:
        flows: list[jax.Array] = []
        for device in device_layouts:
            if device.flow_kind == "wall":
                # Walls carry no flow; the zero vector is never consumed
                # because walls are excluded from the inflow/outflow lists.
                flows.append(jnp.zeros((n_gas,), dtype=float))
                continue
            if device.outflow_index >= 0:
                _, _, _, _, upstream_x = aggregates[device.outflow_index]
                x_src = upstream_x[-1]
            else:
                x_src = device.fixed_composition
            if device.flow_kind == "reservoir":
                flows.append(_reservoir_flow(jnp.asarray(device.fixed_rate, dtype=float), x_src))
            elif device.flow_kind == "mfc":
                flows.append(_mfc_flow(jnp.asarray(device.fixed_rate, dtype=float), x_src))
            elif device.flow_kind == "split_valve":
                flows.append(_split_valve_flow(jnp.asarray(device.fixed_rate, dtype=float), x_src))
            else:  # conductance valve
                _, _, _, upstream_p, _ = aggregates[device.outflow_index]
                if device.inflow_index >= 0:
                    _, _, _, downstream_p, _ = aggregates[device.inflow_index]
                else:
                    # Sink (vent) valve: discharges to the reference pressure.
                    downstream_p = jnp.zeros((n_gas,), dtype=float)
                flows.append(
                    _conductance_valve_flow(
                        jnp.asarray(device.conductance, dtype=float),
                        upstream_p[-1],
                        downstream_p[-1],
                        x_src,
                    )
                )
        return flows

    def rhs(
        _time: Any,
        y: jax.Array,
        parameters: ThermoKineticParameters | None = None,
    ) -> jax.Array:
        aggregates = node_aggregates(y)
        flows = device_flows(aggregates)
        dydt: list[jax.Array] = []

        def segment_sources(
            theta_segment: jax.Array, p_segment: jax.Array, temperature: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            dtheta = model.surface_source_terms(
                theta_segment,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=p_segment,
            )
            dgas = model.gas_source_terms(
                theta_segment,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=p_segment,
            )
            return dtheta, dgas

        for index, layout in enumerate(node_layouts):
            theta, gas, temperature, p, _ = aggregates[index]
            if layout.n_segments > 1:
                dtheta, gas_sources = jax.vmap(
                    lambda th, pp, _temp=temperature: segment_sources(th, pp, _temp)
                )(theta, p)
            else:
                dtheta_seg, gas_source_seg = segment_sources(theta[0], p[0], temperature)
                dtheta = dtheta_seg[jnp.newaxis, :]
                gas_sources = gas_source_seg[jnp.newaxis, :]

            inflow = sum(
                (flows[device_index] for device_index in inflow_devices[index]),
                start=jnp.zeros((n_gas,), dtype=float),
            )
            outflow = sum(
                (flows[device_index] for device_index in outflow_devices[index]),
                start=jnp.zeros((n_gas,), dtype=float),
            )

            if layout.node.node_type is ReactorNodeType.PFR:
                tau = jnp.asarray(layout.segment_tau_s, dtype=float)
                segment_inflows = [inflow] + [gas[s] for s in range(layout.n_segments - 1)]
                dgas = jnp.stack(
                    [
                        (segment_inflows[s] - gas[s]) / jnp.maximum(tau, _EPS)
                        + layout.loading * gas_sources[s]
                        for s in range(layout.n_segments)
                    ]
                )
            else:
                dgas = inflow - outflow + layout.loading * gas_sources[0]

            parts = [jnp.reshape(dtheta, (-1,)), jnp.reshape(dgas, (-1,))]
            if layout.has_temperature:
                if layout.n_segments > 1:
                    rates = jnp.mean(
                        jax.vmap(
                            lambda th, pp, _temp=temperature: model.net_rates_array(
                                th,
                                parameters=parameters,
                                temperature=_temp,
                                gas_partial_pressures=pp,
                            )
                        )(theta, p),
                        axis=0,
                    )
                else:
                    rates = model.net_rates_array(
                        theta[0],
                        parameters=parameters,
                        temperature=temperature,
                        gas_partial_pressures=p[0],
                    )
                q_rxn = energy_source_term(
                    layout.loading * rates,
                    layout.dh_j_per_mol,
                    0.0,
                    temperature,
                    temperature,
                )
                q_wall = sum(
                    (
                        h_coeff * (wall_temperature - temperature)
                        for h_coeff, wall_temperature in layout.wall_terms
                    ),
                    start=jnp.asarray(0.0, dtype=float),
                )
                d_temperature = (q_rxn + q_wall) / jnp.maximum(
                    jnp.asarray(layout.m_cp_j_per_k, dtype=float), _EPS
                )
                parts.append(jnp.asarray([d_temperature], dtype=float))
            dydt.append(jnp.concatenate(parts))
        return jnp.concatenate(dydt)

    return rhs


# ---------------------------------------------------------------------------
# Public solver entry point.
# ---------------------------------------------------------------------------


def _initial_inflow_composition(
    assembled: _AssembledNetwork,
    network_def: ReactorNetworkDef,
    layout_index: int,
) -> jax.Array:
    """Assembly-time estimate of the node inlet composition."""
    n_gas = assembled.node_layouts[layout_index].n_gas
    composition = jnp.zeros((n_gas,), dtype=float)
    has_rate = False
    for _device, device_layout in zip(network_def.devices, assembled.device_layouts, strict=True):
        if device_layout.flow_kind == "wall" or device_layout.inflow_index != layout_index:
            continue
        has_rate = True
        if device_layout.outflow_index >= 0:
            composition = composition + device_layout.fixed_rate * assembled.x_model
        else:
            composition = composition + device_layout.fixed_rate * device_layout.fixed_composition
    if not has_rate:
        return assembled.x_model
    return _mole_fractions(composition)


def _initial_state_vector(
    model: MicrokineticModel,
    network_def: ReactorNetworkDef,
    assembled: _AssembledNetwork,
) -> jax.Array:
    parts: list[jax.Array] = []
    for index, layout in enumerate(assembled.node_layouts):
        node = layout.node
        theta0 = model._coerce_adsorbate_coverages(
            node.initial_surface_coverages if node.initial_surface_coverages else None
        )
        if node.node_type is ReactorNodeType.PFR:
            if layout.inlet_rate > 0.0:
                gas0 = layout.inlet_rate * _initial_inflow_composition(
                    assembled, network_def, index
                )
            else:
                gas0 = jnp.zeros((layout.n_gas,), dtype=float)
            gas0 = jnp.tile(gas0, (layout.n_segments, 1))
            theta0 = jnp.tile(theta0, (layout.n_segments, 1))
        else:
            if node.initial_gas_moles:
                gas0 = _pack_gas_values(model.gas_species, node.initial_gas_moles)
            elif layout.inlet_rate > 0.0:
                tau_scale = node.residence_time_s or node.space_time_s or 1.0
                gas0 = (
                    layout.inlet_rate
                    * tau_scale
                    * _initial_inflow_composition(assembled, network_def, index)
                )
            else:
                gas0 = assembled.x_model
            gas0 = gas0[jnp.newaxis, :]
        parts.append(jnp.reshape(theta0, (-1,)))
        parts.append(jnp.reshape(gas0, (-1,)))
        if layout.has_temperature:
            initial_temperature = (
                node.temperature_k if node.temperature_k is not None else model.temperature
            )
            parts.append(jnp.asarray([initial_temperature], dtype=float))
    return jnp.concatenate(parts)


class ReactorNetwork:
    """Assembled reactor-network solver (experimental).

    Parameters
    ----------
    model:
        The mean-field model shared by all nodes (rates are evaluated at each
        node's own temperature / partial pressures).
    network_def:
        Canonical graph definition.
    parameters:
        Optional explicit kinetic parameters; when ``None`` the model's own
        parameters are used (matching single-reactor execution).
    """

    def __init__(
        self,
        model: MicrokineticModel,
        network_def: ReactorNetworkDef,
        *,
        parameters: ThermoKineticParameters | None = None,
    ) -> None:
        self.model = model
        self.network_def = network_def
        self.parameters = parameters
        self._assembled = _assemble_network(model, network_def, parameters)

    @property
    def n_state(self) -> int:
        return self._assembled.n_state

    def initial_state_vector(self) -> jax.Array:
        return _initial_state_vector(self.model, self.network_def, self._assembled)

    def solve(
        self,
        *,
        t_end: float | None = None,
        num_points: int | None = None,
        initial_state: jax.Array | None = None,
    ) -> NetworkSolution:
        """Time-integrate the network to steady state with diffrax.

        The assembled graph is one coupled ODE system; Kvaerno5 with an
        adaptive PID controller matches the single-reactor wrappers.
        """
        t_end = _coerce_float(
            t_end if t_end is not None else (self.network_def.final_time_s or 100.0),
            field_name="reactor network t_end",
        )
        num_points = _coerce_int(
            num_points if num_points is not None else self.network_def.time_points,
            field_name="reactor network num_points",
        )
        if num_points <= 1:
            raise ValueError("num_points must be > 1")
        if t_end <= 0.0:
            raise ValueError("t_end must be > 0")
        times = jnp.linspace(0.0, t_end, num_points)
        dt0 = max(
            _coerce_float(times[1] - times[0], field_name="reactor network initial step"),
            1.0e-8,
        )
        y0 = initial_state if initial_state is not None else self.initial_state_vector()
        if y0.shape != (self.n_state,):
            raise ValueError(f"initial_state must have shape ({self.n_state},), got {y0.shape}")
        rtol = _coerce_float(self.network_def.rtol, field_name="reactor network rtol")
        atol = _coerce_float(self.network_def.atol, field_name="reactor network atol")
        solve_key = (t_end, num_points, rtol, atol)
        solve_jit = self._assembled.solve_jit_cache.get(solve_key)
        if solve_jit is None:
            rhs = self._assembled.rhs

            def _solve(
                y0_value: jax.Array,
                times_value: jax.Array,
                parameters: ThermoKineticParameters | None,
            ) -> jax.Array:
                def rhs_with_parameters(time: Any, state: jax.Array, _args: Any) -> jax.Array:
                    return cast(jax.Array, rhs(time, state, parameters))

                solution = diffrax.diffeqsolve(
                    diffrax.ODETerm(rhs_with_parameters),
                    solver=diffrax.Kvaerno5(),
                    t0=0.0,
                    t1=t_end,
                    dt0=dt0,
                    y0=y0_value,
                    args=(),
                    saveat=diffrax.SaveAt(ts=times_value),
                    stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
                    max_steps=1_048_576,
                    throw=True,
                )
                return jnp.asarray(solution.ys)

            solve_jit = jax.jit(_solve)
            self._assembled.solve_jit_cache[solve_key] = solve_jit
        runtime_parameters = (
            self.parameters if self.parameters is not None else self.model._runtime_parameters(None)
        )
        states = jnp.asarray(solve_jit(y0, times, runtime_parameters))
        nodes: dict[str, NodeSolution] = {}
        for layout in self._assembled.node_layouts:
            slice_start = layout.offset
            slice_end = slice_start + layout.width
            node_states = states[:, slice_start:slice_end]
            theta_span = layout.n_segments * layout.n_ads
            gas_end = theta_span + layout.n_segments * layout.n_gas
            theta_segments = jnp.reshape(
                node_states[:, :theta_span], (node_states.shape[0], layout.n_segments, layout.n_ads)
            )
            gas_segments = jnp.reshape(
                node_states[:, theta_span:gas_end],
                (node_states.shape[0], layout.n_segments, layout.n_gas),
            )
            if layout.n_segments > 1:
                full_coverages = jax.vmap(self.model.full_coverages)(theta_segments[:, -1, :])
                molar_flows = gas_segments[:, -1, :]
                molar_amounts = None
            else:
                full_coverages = jax.vmap(self.model.full_coverages)(theta_segments[:, 0, :])
                molar_amounts = gas_segments[:, 0, :]
                molar_flows = None
            # Project the full-coverage matrix onto the surface species
            # columns so the observable columns align with ``surface_species``.
            surface_indices = tuple(self.model.network.surface_indices)
            surface_coverages = full_coverages[:, jnp.asarray(surface_indices)]
            temperatures = None
            if layout.has_temperature:
                temperatures = node_states[:, layout.temperature_offset]
            nodes[layout.node.id] = NodeSolution(
                node_type=layout.node.node_type.value,
                surface_coverages=surface_coverages,
                surface_species=tuple(
                    self.model.network.species_names[idx] for idx in surface_indices
                ),
                gas_species=tuple(self.model.gas_species),
                molar_flows=molar_flows,
                molar_amounts=molar_amounts,
                gas_temperatures_k=temperatures,
            )
        return NetworkSolution(times=times, nodes=nodes, final_state=states[-1])


def pfr_as_cstr_chain(
    pfr_node: ReactorNode,
    *,
    feed_rate_mol_s: float,
    feed_mole_fractions: Mapping[str, float],
) -> ReactorNetworkDef:
    """Expand a PFR node into an explicit chain of CSTR nodes.

    This is the chain-of-CSTR (pfr_0d) validation path: the returned network
    reproduces the PFR node's internal segment chain as first-class nodes, so
    both formulations can be cross-checked against each other.
    """
    if pfr_node.node_type is not ReactorNodeType.PFR:
        raise ValueError("pfr_as_cstr_chain requires a PFR node")
    segments = _coerce_int(pfr_node.pfr_segments, field_name="pfr_node.pfr_segments")
    tau_total = (
        _coerce_float(pfr_node.space_time_s, field_name="pfr_node.space_time_s")
        if pfr_node.space_time_s is not None
        else 1.0
    )
    nodes = tuple(
        ReactorNode(
            id=f"{pfr_node.id}_seg{segment + 1}",
            node_type=ReactorNodeType.CSTR,
            residence_time_s=tau_total / segments,
            site_loading_mol=pfr_node.site_loading_mol,
            energy_enabled=pfr_node.energy_enabled,
            total_heat_capacity_j_per_k=pfr_node.total_heat_capacity_j_per_k,
            reaction_enthalpies_ev=dict(pfr_node.reaction_enthalpies_ev),
            initial_surface_coverages=dict(pfr_node.initial_surface_coverages),
            temperature_k=pfr_node.temperature_k,
        )
        for segment in range(segments)
    )
    devices = [
        FlowDevice(
            id=f"feed_{pfr_node.id}",
            device_type=FlowDeviceType.MASS_FLOW_CONTROLLER,
            upstream=None,
            downstream=nodes[0].id,
            mass_flow_rate_mol_s=_coerce_float(feed_rate_mol_s, field_name="feed_rate_mol_s"),
            mole_fractions=dict(feed_mole_fractions),
        )
    ]
    for segment in range(segments - 1):
        devices.append(
            FlowDevice(
                id=f"link_{pfr_node.id}_{segment + 1}",
                device_type=FlowDeviceType.MASS_FLOW_CONTROLLER,
                upstream=nodes[segment].id,
                downstream=nodes[segment + 1].id,
                mass_flow_rate_mol_s=_coerce_float(feed_rate_mol_s, field_name="feed_rate_mol_s"),
            )
        )
    return ReactorNetworkDef(nodes=nodes, devices=tuple(devices))
