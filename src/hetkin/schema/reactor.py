#!/usr/bin/env python3
"""
Canonical reactor-network schema (experimental).

This module adds the *network* layer on top of the existing single-reactor
contract (``ReactorEnergyOptions`` / ``MeanfieldReactorContract``).  It is
strictly additive: no existing schema field or default behaviour changes.

A network is an arbitrary graph whose nodes are reactors (CSTR / PFR / batch)
and whose edges are flow devices (reservoir feed, mass flow controller,
valve, wall).  Recirculation loops are ordinary cycles in the graph.

Serialization is strict: ``reactor_network_from_dict`` raises on any field it
does not consume (zero silent drops), so payloads round-trip losslessly
through ``reactor_network_to_dict``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import cast

from .validation import (
    SchemaValidationError,
    copy_mapping_str_float,
    copy_metadata,
    ensure_finite,
    ensure_integer,
    ensure_non_empty_name,
    ensure_non_negative,
    ensure_positive,
)


@dataclass(frozen=True, slots=True)
class ReactorContractDef:
    """Typed single-reactor contract formerly carried only in problem metadata."""

    reactor_type: str
    reactor_mode: str
    geometry: dict[str, object] = field(default_factory=dict)
    gas_state: dict[str, object] = field(default_factory=dict)
    executable: dict[str, object] = field(default_factory=dict)
    tpd: dict[str, object] = field(default_factory=dict)
    transport: dict[str, object] = field(default_factory=dict)
    transient: bool | None = None
    surface_count: int | None = None
    surface_phase_count: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reactor_type", ensure_non_empty_name("reactor type", self.reactor_type)
        )
        object.__setattr__(
            self, "reactor_mode", ensure_non_empty_name("reactor mode", self.reactor_mode)
        )
        object.__setattr__(
            self, "geometry", copy_metadata(self.geometry, field_name="reactor geometry")
        )
        object.__setattr__(
            self, "gas_state", copy_metadata(self.gas_state, field_name="reactor gas state")
        )
        object.__setattr__(
            self, "executable", copy_metadata(self.executable, field_name="reactor executable")
        )
        object.__setattr__(self, "tpd", copy_metadata(self.tpd, field_name="reactor tpd"))
        object.__setattr__(
            self, "transport", copy_metadata(self.transport, field_name="reactor transport")
        )
        if self.surface_count is not None:
            value = ensure_integer(self.surface_count, field_name="reactor surface_count")
            if value < 0:
                raise SchemaValidationError("reactor surface_count must be >= 0")
            object.__setattr__(self, "surface_count", value)
        if self.surface_phase_count is not None:
            value = ensure_integer(
                self.surface_phase_count, field_name="reactor surface_phase_count"
            )
            if value < 0:
                raise SchemaValidationError("reactor surface_phase_count must be >= 0")
            object.__setattr__(self, "surface_phase_count", value)
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="reactor contract metadata")
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> ReactorContractDef:
        known = {
            "reactor_type",
            "reactor_mode",
            "geometry",
            "gas_state",
            "executable",
            "tpd",
            "transport",
            "transient",
            "surface_count",
            "surface_phase_count",
            "metadata",
        }
        raw_metadata = payload.get("metadata")
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        metadata.update(
            {str(key): value for key, value in payload.items() if str(key) not in known}
        )
        raw_transient = payload.get("transient")
        transient: bool | None = raw_transient if isinstance(raw_transient, bool) else None
        return cls(
            reactor_type=str(payload.get("reactor_type", "")),
            reactor_mode=str(payload.get("reactor_mode", "")),
            geometry=_mapping_copy(payload.get("geometry")),
            gas_state=_mapping_copy(payload.get("gas_state")),
            executable=_mapping_copy(payload.get("executable")),
            tpd=_mapping_copy(payload.get("tpd")),
            transport=_mapping_copy(payload.get("transport")),
            transient=transient,
            surface_count=(
                None
                if payload.get("surface_count") is None
                else ensure_integer(
                    payload.get("surface_count"), field_name="reactor surface_count"
                )
            ),
            surface_phase_count=(
                None
                if payload.get("surface_phase_count") is None
                else ensure_integer(
                    payload.get("surface_phase_count"), field_name="reactor surface_phase_count"
                )
            ),
            metadata=metadata,
        )

    def to_mapping(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "reactor_type": self.reactor_type,
            "reactor_mode": self.reactor_mode,
        }
        if self.geometry:
            payload["geometry"] = dict(self.geometry)
        if self.gas_state:
            payload["gas_state"] = dict(self.gas_state)
        if self.executable:
            payload["executable"] = dict(self.executable)
        if self.tpd:
            payload["tpd"] = dict(self.tpd)
        if self.transport:
            payload["transport"] = dict(self.transport)
        if self.transient is not None:
            payload["transient"] = self.transient
        if self.surface_count is not None:
            payload["surface_count"] = self.surface_count
        if self.surface_phase_count is not None:
            payload["surface_phase_count"] = self.surface_phase_count
        payload.update(self.metadata)
        return payload


def _mapping_copy(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    return {}


class ReactorNodeType(str, Enum):
    """Supported reactor node kinds in a network."""

    CSTR = "cstr"
    PFR = "pfr"
    BATCH = "batch"


class FlowDeviceType(str, Enum):
    """Supported flow-device kinds in a network.

    - ``RESERVOIR``: fixed-composition, fixed-rate source injected into a node.
    - ``MASS_FLOW_CONTROLLER``: transfers flow between two nodes at a fixed
      total rate; with ``upstream=None`` it behaves like an inline reservoir
      with the device's own ``mole_fractions``.
    - ``VALVE``: transfers flow from ``upstream`` to ``downstream``; either a
      fixed ``split_fraction`` of the upstream node's device outflow, or a
      pressure-driven check valve driven by ``valve_conductance``.
    - ``WALL``: heat-transfer device attached to one reactor
      (``upstream == downstream``), adds ``hA * (T_wall - T)`` to its energy
      balance.
    """

    RESERVOIR = "reservoir"
    MASS_FLOW_CONTROLLER = "mass_flow_controller"
    VALVE = "valve"
    WALL = "wall"


@dataclass(frozen=True, slots=True)
class ReactorNode:
    """One reactor node of a network.

    Parameters
    ----------
    id:
        Unique node name.
    node_type:
        CSTR / PFR / BATCH.
    volume_m3:
        Reactor volume.  When given, partial pressures are computed from the
        constant-volume ideal-gas relation; when ``None`` the total-pressure
        (mole-fraction) mode of the mean-field model is used.
    residence_time_s:
        CSTR residence time.  Used to scale the initial gas holdup (a CSTR in
        the network holds moles, so the holdup magnitude sets the effective
        residence time).
    space_time_s:
        PFR space time (tau).  A PFR node is integrated as an internal chain
        of ``pfr_segments`` CSTR segments (the chain-of-CSTR / pfr_0d
        approximation).
    pfr_segments:
        Number of CSTR segments for a PFR node.
    length_m:
        Physical PFR length.  Reserved metadata carried for Cantera parity;
        the p0 chain-of-CSTR solver is space-time parameterized and does not
        consume it.
    site_loading_mol:
        Total moles of surface sites in the reactor.
    energy_enabled:
        Whether the node carries an energy-balance temperature state.  When
        ``False`` the node is isothermal at ``temperature_k`` (or the model
        temperature).
    total_heat_capacity_j_per_k:
        Thermal mass m*Cp for the temperature ODE; required when
        ``energy_enabled`` is True.
    reaction_enthalpies_ev:
        Per-reaction DeltaH in eV (keys are reaction labels).  Labels absent
        from the map default to 0.0; labels not present in the mechanism are
        rejected by the network builder.
    initial_gas_moles:
        Initial gas holdup (mol) for CSTR / batch nodes.
    initial_surface_coverages:
        Initial adsorbate coverages for this node.
    temperature_k:
        Node temperature when ``energy_enabled`` is False (defaults to the
        model temperature) or the initial temperature when enabled.
    """

    id: str
    node_type: ReactorNodeType
    volume_m3: float | None = None
    residence_time_s: float | None = None
    space_time_s: float | None = None
    pfr_segments: int = 4
    length_m: float | None = None
    site_loading_mol: float = 1.0
    energy_enabled: bool = False
    total_heat_capacity_j_per_k: float | None = None
    reaction_enthalpies_ev: dict[str, float] = field(default_factory=dict)
    initial_gas_moles: dict[str, float] = field(default_factory=dict)
    initial_surface_coverages: dict[str, float] = field(default_factory=dict)
    temperature_k: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", ensure_non_empty_name("reactor node", self.id))
        node_type = (
            self.node_type.value
            if isinstance(self.node_type, ReactorNodeType)
            else str(self.node_type).strip().lower()
        )
        if node_type not in {item.value for item in ReactorNodeType}:
            raise SchemaValidationError(
                f"reactor node type must be one of "
                f"{[item.value for item in ReactorNodeType]}; got {node_type!r}"
            )
        object.__setattr__(self, "node_type", ReactorNodeType(node_type))
        if self.volume_m3 is not None:
            object.__setattr__(
                self, "volume_m3", ensure_positive(self.volume_m3, field_name="node volume_m3")
            )
        if self.residence_time_s is not None:
            object.__setattr__(
                self,
                "residence_time_s",
                ensure_positive(self.residence_time_s, field_name="node residence_time_s"),
            )
        if self.space_time_s is not None:
            object.__setattr__(
                self,
                "space_time_s",
                ensure_positive(self.space_time_s, field_name="node space_time_s"),
            )
        if self.length_m is not None:
            object.__setattr__(
                self, "length_m", ensure_positive(self.length_m, field_name="node length_m")
            )
        segments = ensure_integer(self.pfr_segments, field_name="pfr_segments")
        if segments <= 0:
            raise SchemaValidationError("pfr_segments must be > 0")
        object.__setattr__(self, "pfr_segments", segments)
        object.__setattr__(
            self,
            "site_loading_mol",
            ensure_positive(self.site_loading_mol, field_name="node site_loading_mol"),
        )
        if self.energy_enabled and self.total_heat_capacity_j_per_k is None:
            raise SchemaValidationError(
                f"reactor node {self.id!r}: energy_enabled=True requires "
                "total_heat_capacity_j_per_k"
            )
        if self.total_heat_capacity_j_per_k is not None:
            object.__setattr__(
                self,
                "total_heat_capacity_j_per_k",
                ensure_positive(
                    self.total_heat_capacity_j_per_k,
                    field_name="node total_heat_capacity_j_per_k",
                ),
            )
        enthalpies = copy_mapping_str_float(
            self.reaction_enthalpies_ev, field_name=f"node {self.id!r} reaction_enthalpies_ev"
        )
        object.__setattr__(self, "reaction_enthalpies_ev", enthalpies)
        initial_moles = copy_mapping_str_float(
            self.initial_gas_moles, field_name=f"node {self.id!r} initial_gas_moles"
        )
        for key, value in initial_moles.items():
            initial_moles[key] = ensure_non_negative(value, field_name=f"initial_gas_moles[{key}]")
        object.__setattr__(self, "initial_gas_moles", initial_moles)
        coverages = copy_mapping_str_float(
            self.initial_surface_coverages,
            field_name=f"node {self.id!r} initial_surface_coverages",
        )
        for key, value in coverages.items():
            coverages[key] = ensure_non_negative(
                value, field_name=f"initial_surface_coverages[{key}]"
            )
        object.__setattr__(self, "initial_surface_coverages", coverages)
        if self.temperature_k is not None:
            object.__setattr__(
                self,
                "temperature_k",
                ensure_positive(self.temperature_k, field_name="node temperature_k"),
            )


@dataclass(frozen=True, slots=True)
class FlowDevice:
    """One flow/heat device of a network.

    Device semantics:

    - ``RESERVOIR``: ``downstream`` node receives a constant flow
      ``total_flow_rate_mol_s * mole_fractions``.
    - ``MASS_FLOW_CONTROLLER``: ``downstream`` receives
      ``mass_flow_rate_mol_s`` at the composition of ``upstream`` (or of the
      device's own ``mole_fractions`` when ``upstream`` is ``None``).  With
      ``downstream=None`` the device is a sink that draws flow out of
      ``upstream`` into the void.
    - ``VALVE`` with ``split_fraction``: the upstream node's total device
      outflow is distributed between its outflow devices; a split valve takes
      ``split_fraction`` of that total.  Fractions per node must sum < 1.
    - ``VALVE`` with ``valve_conductance``: check-valve flow
      ``Cv * max(p_up - p_down, 0)`` at upstream composition.  With
      ``downstream=None`` the valve is a vent (sink).
    - ``WALL``: ``upstream == downstream`` reactor node; contributes
      ``heat_transfer_coefficient_w_m2_k * heat_transfer_area_m2 *
      (wall_temperature_k - T)`` to the node energy balance, i.e. the area
      times the coefficient in W m^-2 K^-1 gives the W/K exchange term.
    """

    id: str
    device_type: FlowDeviceType
    upstream: str | None = None
    downstream: str | None = None
    total_flow_rate_mol_s: float | None = None
    mass_flow_rate_mol_s: float | None = None
    mole_fractions: dict[str, float] = field(default_factory=dict)
    split_fraction: float | None = None
    valve_conductance: float | None = None
    heat_transfer_coefficient_w_m2_k: float | None = None
    wall_temperature_k: float | None = None
    heat_transfer_area_m2: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", ensure_non_empty_name("flow device", self.id))
        device_type = (
            self.device_type.value
            if isinstance(self.device_type, FlowDeviceType)
            else str(self.device_type).strip().lower()
        )
        if device_type not in {item.value for item in FlowDeviceType}:
            raise SchemaValidationError(
                f"flow device type must be one of {[item.value for item in FlowDeviceType]}; "
                f"got {device_type!r}"
            )
        object.__setattr__(self, "device_type", FlowDeviceType(device_type))
        if self.upstream is not None:
            object.__setattr__(
                self, "upstream", ensure_non_empty_name("device upstream", self.upstream)
            )
        if self.downstream is not None:
            object.__setattr__(
                self, "downstream", ensure_non_empty_name("device downstream", self.downstream)
            )
        if self.mole_fractions:
            fractions = copy_mapping_str_float(
                self.mole_fractions, field_name=f"device {self.id!r} mole_fractions"
            )
            for key, value in fractions.items():
                fractions[key] = ensure_non_negative(value, field_name=f"mole_fractions[{key}]")
            if sum(fractions.values()) <= 0.0:
                raise SchemaValidationError(
                    f"device {self.id!r} mole_fractions must have positive total"
                )
            object.__setattr__(self, "mole_fractions", fractions)

        device_type = self.device_type
        if device_type is FlowDeviceType.RESERVOIR:
            if self.upstream is not None:
                raise SchemaValidationError(
                    f"reservoir device {self.id!r} must not define upstream"
                )
            if self.downstream is None:
                raise SchemaValidationError(f"reservoir device {self.id!r} requires downstream")
            if self.total_flow_rate_mol_s is None:
                raise SchemaValidationError(
                    f"reservoir device {self.id!r} requires total_flow_rate_mol_s"
                )
            if not self.mole_fractions:
                raise SchemaValidationError(f"reservoir device {self.id!r} requires mole_fractions")
        elif device_type is FlowDeviceType.MASS_FLOW_CONTROLLER:
            # ``downstream=None`` makes the device a sink: it draws flow out
            # of ``upstream`` (or the reservoir composition when upstream is
            # None is disallowed for sinks) into the void.
            if self.downstream is None and self.upstream is None:
                raise SchemaValidationError(
                    f"mass flow controller {self.id!r} sink requires upstream"
                )
            if self.mass_flow_rate_mol_s is None:
                raise SchemaValidationError(
                    f"mass flow controller {self.id!r} requires mass_flow_rate_mol_s"
                )
            if self.upstream is None and not self.mole_fractions:
                raise SchemaValidationError(
                    f"mass flow controller {self.id!r} with no upstream requires mole_fractions"
                )
        elif device_type is FlowDeviceType.VALVE:
            if self.upstream is None:
                raise SchemaValidationError(f"valve {self.id!r} requires upstream")
            # ``downstream=None`` is a sink (vent) valve.
            if (self.split_fraction is None) == (self.valve_conductance is None):
                raise SchemaValidationError(
                    f"valve {self.id!r} requires exactly one of split_fraction or valve_conductance"
                )
        elif device_type is FlowDeviceType.WALL:
            if self.upstream is None or self.upstream != self.downstream:
                raise SchemaValidationError(
                    f"wall device {self.id!r} requires upstream == downstream"
                )
            if self.heat_transfer_coefficient_w_m2_k is None:
                raise SchemaValidationError(
                    f"wall device {self.id!r} requires heat_transfer_coefficient_w_m2_k"
                )
            if self.wall_temperature_k is None:
                raise SchemaValidationError(f"wall device {self.id!r} requires wall_temperature_k")
        if self.total_flow_rate_mol_s is not None:
            object.__setattr__(
                self,
                "total_flow_rate_mol_s",
                ensure_positive(
                    self.total_flow_rate_mol_s, field_name="device total_flow_rate_mol_s"
                ),
            )
        if self.mass_flow_rate_mol_s is not None:
            object.__setattr__(
                self,
                "mass_flow_rate_mol_s",
                ensure_positive(
                    self.mass_flow_rate_mol_s, field_name="device mass_flow_rate_mol_s"
                ),
            )
        if self.split_fraction is not None:
            fraction = ensure_finite(self.split_fraction, field_name="split_fraction")
            if not (0.0 <= fraction < 1.0):
                raise SchemaValidationError("split_fraction must be in [0, 1)")
            object.__setattr__(self, "split_fraction", fraction)
        if self.valve_conductance is not None:
            object.__setattr__(
                self,
                "valve_conductance",
                ensure_non_negative(self.valve_conductance, field_name="device valve_conductance"),
            )
        if self.heat_transfer_coefficient_w_m2_k is not None:
            object.__setattr__(
                self,
                "heat_transfer_coefficient_w_m2_k",
                ensure_non_negative(
                    self.heat_transfer_coefficient_w_m2_k,
                    field_name="device heat_transfer_coefficient_w_m2_k",
                ),
            )
        if self.wall_temperature_k is not None:
            object.__setattr__(
                self,
                "wall_temperature_k",
                ensure_positive(self.wall_temperature_k, field_name="device wall_temperature_k"),
            )
        object.__setattr__(
            self,
            "heat_transfer_area_m2",
            ensure_positive(
                self.heat_transfer_area_m2,
                field_name="device heat_transfer_area_m2",
            ),
        )


@dataclass(frozen=True, slots=True)
class ReactorNetworkDef:
    """One reactor-network problem: nodes plus flow devices.

    The network is integrated in time by the execution layer; ``final_time_s``
    and ``time_points`` fall back to the solver request's meanfield numerics
    when left unset.  Capability level: experimental.
    """

    nodes: tuple[ReactorNode, ...]
    devices: tuple[FlowDevice, ...] = ()
    final_time_s: float | None = None
    time_points: int = 200
    rtol: float = 1.0e-8
    atol: float = 1.0e-10
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        if not nodes:
            raise SchemaValidationError("reactor network must define at least one node")
        node_ids = [node.id for node in nodes]
        if len(set(node_ids)) != len(node_ids):
            raise SchemaValidationError(f"duplicate reactor node id: {node_ids!r}")
        object.__setattr__(self, "nodes", nodes)
        devices = tuple(self.devices)
        device_ids = [device.id for device in devices]
        if len(set(device_ids)) != len(device_ids):
            raise SchemaValidationError(f"duplicate flow device id: {device_ids!r}")
        node_id_set = set(node_ids)
        for device in devices:
            for ref in (device.upstream, device.downstream):
                if ref is not None and ref not in node_id_set:
                    raise SchemaValidationError(
                        f"flow device {device.id!r} references unknown node {ref!r}"
                    )
        object.__setattr__(self, "devices", devices)
        if self.final_time_s is not None:
            object.__setattr__(
                self, "final_time_s", ensure_positive(self.final_time_s, field_name="final_time_s")
            )
        points = ensure_integer(self.time_points, field_name="reactor network time_points")
        if points <= 1:
            raise SchemaValidationError("reactor network time_points must be > 1")
        object.__setattr__(self, "time_points", points)
        object.__setattr__(
            self, "rtol", ensure_positive(self.rtol, field_name="reactor network rtol")
        )
        object.__setattr__(
            self, "atol", ensure_positive(self.atol, field_name="reactor network atol")
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="reactor network metadata"),
        )
        _validate_split_fractions(self.devices)


def _validate_split_fractions(devices: tuple[FlowDevice, ...]) -> None:
    by_upstream: dict[str, float] = {}
    for device in devices:
        if (
            device.device_type is FlowDeviceType.VALVE
            and device.split_fraction is not None
            and device.upstream is not None
        ):
            by_upstream[device.upstream] = (
                by_upstream.get(device.upstream, 0.0) + device.split_fraction
            )
    for node_id, total in by_upstream.items():
        if total >= 1.0:
            raise SchemaValidationError(
                f"split fractions on node {node_id!r} sum to {total:.6f}; must be < 1.0"
            )


def reactor_network_to_dict(network: ReactorNetworkDef) -> dict[str, object]:
    """Serialize a network definition to a JSON-friendly payload."""
    return {
        "nodes": [_reactor_node_to_dict(node) for node in network.nodes],
        "devices": [_flow_device_to_dict(device) for device in network.devices],
        "final_time_s": network.final_time_s,
        "time_points": network.time_points,
        "rtol": network.rtol,
        "atol": network.atol,
        "metadata": dict(network.metadata),
    }


def _reactor_node_to_dict(node: ReactorNode) -> dict[str, object]:
    return {
        "id": node.id,
        "node_type": node.node_type.value,
        "volume_m3": node.volume_m3,
        "residence_time_s": node.residence_time_s,
        "space_time_s": node.space_time_s,
        "pfr_segments": node.pfr_segments,
        "length_m": node.length_m,
        "site_loading_mol": node.site_loading_mol,
        "energy_enabled": node.energy_enabled,
        "total_heat_capacity_j_per_k": node.total_heat_capacity_j_per_k,
        "reaction_enthalpies_ev": dict(node.reaction_enthalpies_ev),
        "initial_gas_moles": dict(node.initial_gas_moles),
        "initial_surface_coverages": dict(node.initial_surface_coverages),
        "temperature_k": node.temperature_k,
    }


def _flow_device_to_dict(device: FlowDevice) -> dict[str, object]:
    return {
        "id": device.id,
        "device_type": device.device_type.value,
        "upstream": device.upstream,
        "downstream": device.downstream,
        "total_flow_rate_mol_s": device.total_flow_rate_mol_s,
        "mass_flow_rate_mol_s": device.mass_flow_rate_mol_s,
        "mole_fractions": dict(device.mole_fractions),
        "split_fraction": device.split_fraction,
        "valve_conductance": device.valve_conductance,
        "heat_transfer_coefficient_w_m2_k": device.heat_transfer_coefficient_w_m2_k,
        "wall_temperature_k": device.wall_temperature_k,
        "heat_transfer_area_m2": device.heat_transfer_area_m2,
    }


def reactor_network_from_dict(payload: Mapping[str, object]) -> ReactorNetworkDef:
    """Parse a network payload with zero silent drops.

    Every top-level, node-level and device-level field must be consumed;
    unknown fields raise :class:`SchemaValidationError` listing them.
    """

    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            f"reactor_network payload must be a mapping, got {type(payload).__name__}"
        )
    known_top = {
        "nodes",
        "devices",
        "final_time_s",
        "time_points",
        "rtol",
        "atol",
        "metadata",
    }
    _reject_unknown("reactor_network", payload, known_top)
    raw_nodes = payload.get("nodes")
    if not isinstance(raw_nodes, (list, tuple)) or not raw_nodes:
        raise SchemaValidationError("reactor_network payload requires non-empty 'nodes' list")
    raw_devices = payload.get("devices", ())
    if not isinstance(raw_devices, (list, tuple)):
        raise SchemaValidationError("reactor_network 'devices' must be a list")
    nodes = tuple(_reactor_node_from_dict(item) for item in raw_nodes)
    devices = tuple(_flow_device_from_dict(item) for item in raw_devices)
    return ReactorNetworkDef(
        nodes=nodes,
        devices=devices,
        final_time_s=_optional_float(payload.get("final_time_s"), "final_time_s"),
        time_points=_coerce_int(payload.get("time_points", 200), "time_points"),
        rtol=_coerce_float(payload.get("rtol", 1.0e-8), "rtol"),
        atol=_coerce_float(payload.get("atol", 1.0e-10), "atol"),
        metadata=_optional_mapping(payload.get("metadata")),
    )


def _reject_unknown(section: str, payload: Mapping[str, object], known: set[str]) -> None:
    unknown = [key for key in payload if key not in known]
    if unknown:
        raise SchemaValidationError(
            f"unknown {section} field(s): {sorted(unknown)}; supported: {sorted(known)}"
        )


def _reactor_node_from_dict(payload: Mapping[str, object]) -> ReactorNode:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            f"reactor node payload must be a mapping, got {type(payload).__name__}"
        )
    known = {
        "id",
        "node_type",
        "volume_m3",
        "residence_time_s",
        "space_time_s",
        "pfr_segments",
        "length_m",
        "site_loading_mol",
        "energy_enabled",
        "total_heat_capacity_j_per_k",
        "reaction_enthalpies_ev",
        "initial_gas_moles",
        "initial_surface_coverages",
        "temperature_k",
    }
    _reject_unknown("reactor node", payload, known)
    if "id" not in payload or "node_type" not in payload:
        raise SchemaValidationError("reactor node payload requires 'id' and 'node_type'")
    return ReactorNode(
        id=str(payload["id"]),
        node_type=cast(ReactorNodeType, str(payload["node_type"])),
        volume_m3=_optional_float(payload.get("volume_m3"), "node volume_m3"),
        residence_time_s=_optional_float(payload.get("residence_time_s"), "node residence_time_s"),
        space_time_s=_optional_float(payload.get("space_time_s"), "node space_time_s"),
        pfr_segments=_coerce_int(payload.get("pfr_segments", 4), "node pfr_segments"),
        length_m=_optional_float(payload.get("length_m"), "node length_m"),
        site_loading_mol=_coerce_float(
            payload.get("site_loading_mol", 1.0), "node site_loading_mol"
        ),
        energy_enabled=bool(payload.get("energy_enabled", False)),
        total_heat_capacity_j_per_k=_optional_float(
            payload.get("total_heat_capacity_j_per_k"), "node total_heat_capacity_j_per_k"
        ),
        reaction_enthalpies_ev=_string_float_mapping(payload.get("reaction_enthalpies_ev", {})),
        initial_gas_moles=_string_float_mapping(payload.get("initial_gas_moles", {})),
        initial_surface_coverages=_string_float_mapping(
            payload.get("initial_surface_coverages", {})
        ),
        temperature_k=_optional_float(payload.get("temperature_k"), "node temperature_k"),
    )


def _flow_device_from_dict(payload: Mapping[str, object]) -> FlowDevice:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            f"flow device payload must be a mapping, got {type(payload).__name__}"
        )
    known = {
        "id",
        "device_type",
        "upstream",
        "downstream",
        "total_flow_rate_mol_s",
        "mass_flow_rate_mol_s",
        "mole_fractions",
        "split_fraction",
        "valve_conductance",
        "heat_transfer_coefficient_w_m2_k",
        "wall_temperature_k",
        "heat_transfer_area_m2",
    }
    _reject_unknown("flow device", payload, known)
    if "id" not in payload or "device_type" not in payload:
        raise SchemaValidationError("flow device payload requires 'id' and 'device_type'")
    return FlowDevice(
        id=str(payload["id"]),
        device_type=cast(FlowDeviceType, str(payload["device_type"])),
        upstream=_optional_string(payload.get("upstream")),
        downstream=_optional_string(payload.get("downstream")),
        total_flow_rate_mol_s=_optional_float(
            payload.get("total_flow_rate_mol_s"), "device total_flow_rate_mol_s"
        ),
        mass_flow_rate_mol_s=_optional_float(
            payload.get("mass_flow_rate_mol_s"), "device mass_flow_rate_mol_s"
        ),
        mole_fractions=_string_float_mapping(payload.get("mole_fractions", {})),
        split_fraction=_optional_float(payload.get("split_fraction"), "device split_fraction"),
        valve_conductance=_optional_float(
            payload.get("valve_conductance"), "device valve_conductance"
        ),
        heat_transfer_coefficient_w_m2_k=_optional_float(
            payload.get("heat_transfer_coefficient_w_m2_k"),
            "device heat_transfer_coefficient_w_m2_k",
        ),
        wall_temperature_k=_optional_float(
            payload.get("wall_temperature_k"), "device wall_temperature_k"
        ),
        heat_transfer_area_m2=_coerce_float(
            payload.get("heat_transfer_area_m2", 1.0), "device heat_transfer_area_m2"
        ),
    )


def _optional_float(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    return ensure_finite(value, field_name=field_name)


def _coerce_float(value: object, field_name: str) -> float:
    return ensure_finite(value, field_name=field_name)


def _coerce_int(value: object, field_name: str) -> int:
    return ensure_integer(value, field_name=field_name)


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_mapping(value: object) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"metadata must be a mapping, got {type(value).__name__}")
    return dict(value)


def _string_float_mapping(value: object) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SchemaValidationError(
            f"expected a string-to-float mapping, got {type(value).__name__}"
        )
    result: dict[str, float] = {}
    for key, item in value.items():
        result[str(key)] = ensure_finite(item, field_name=f"mapping[{key}]")
    return result


__all__ = [
    "FlowDevice",
    "FlowDeviceType",
    "ReactorContractDef",
    "ReactorNetworkDef",
    "ReactorNode",
    "ReactorNodeType",
    "reactor_network_from_dict",
    "reactor_network_to_dict",
]
