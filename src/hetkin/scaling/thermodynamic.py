#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Thermodynamic descriptor scaler (CatMAP ThermodynamicScaler analog).

CatMAP alignment
----------------
This module mirrors the semantics of ``catmap/scalers/thermodynamic_scaler.py``:
CatMAP's ``ThermodynamicScaler`` treats *temperature / pressure / potential* as
descriptors and keeps the energetics constant (``get_electronic_energies`` returns
the fixed formation energies while ``get_thermodynamic_energies`` applies the swept
thermodynamic state).

HetKin formulation
------------------
Instead of CatMAP's energy-dict return values, :class:`ThermoDescriptorScaler`
projects each thermodynamic descriptor point into a canonical
``ProblemDefinition`` whose ``ConditionSet`` carries the swept state
(``temperature_k``, ``total_pressure_bar``, ``potential_v``, ``ph``). The standard
``schema -> compile -> execution`` pipeline then evaluates the point, so a voltage
axis automatically dispatches to :class:`~hetkin.electrochem.ElectrochemicalMicrokineticModel`
and a temperature/pressure axis to :class:`~hetkin.meanfield.MicrokineticModel`.

Axis semantics (matching CatMAP descriptors):
- ``voltage``: electrode potential in V vs. SHE. For an elementary step with
  ``ElectrochemAdjustment(electrons_transferred=n, symmetry_factor=beta)`` the
  forward barrier shifts by ``beta * n * U`` (Butler-Volmer/CHE convention,
  identical to ``ElectrochemicalMicrokineticModel.effective_activation_energy``).
  A voltage axis on a problem without electrochem adjustments is inert, which is
  semantically consistent with the compile pipeline (potential only changes
  barriers when ``electrons_transferred > 0``).
- ``temperature``: absolute temperature in K (Arrhenius rate constants).
- ``pressure``: total pressure in bar; gas partial pressures scale as
  ``mole_fraction * total_pressure_bar`` at compile time. With ``log_scale=True``
  the axis values are ``log10(P/bar)``, matching CatMAP's ``logPressure``
  descriptor (``P = 10**logPressure``).
- ``ph``: solution pH used for CHE proton-electron free-energy shifts of virtual
  electrochemical species (``ConditionSet.ph``).
- ``concentration``: gas-phase species partial pressure in bar (CatMAP
  ``ConcentrationScaler`` analog). A plain axis with ``species="CO_g"`` sets
  that species' partial pressure directly while every other gas keeps its
  template partial pressure. A ``ratio_pair=("CO2_g", "CO_g")`` axis value
  ``r`` is a partial-pressure ratio: ``P_CO2 / P_CO = r`` with
  ``P_CO2 + P_CO`` equal to the template's total gas partial-pressure budget
  (the sum of ``mole_fraction * total_pressure_bar`` after
  ``species_activities`` overrides, mirroring the compile pipeline). Partial
  pressures are written into ``ConditionSet.species_activities``, which the
  compile pipeline applies as per-species gas partial-pressure overrides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from enum import Enum

import numpy as np

from hetkin.schema import ConditionSet, ProblemDefinition, SolverFamily, SpeciesPhase
from hetkin.schema.validation import SchemaValidationError


class ThermoAxisKind(str, Enum):
    """Kind of thermodynamic descriptor axis."""

    VOLTAGE = "voltage"
    TEMPERATURE = "temperature"
    PRESSURE = "pressure"
    PH = "ph"
    CONCENTRATION = "concentration"


@dataclass(frozen=True, slots=True)
class ThermoAxis:
    """One swept thermodynamic descriptor axis.

    Parameters
    ----------
    name:
        Descriptor label recorded in result points (e.g. ``"U"``, ``"T"``,
        ``"P"``). Names must be unique within one scaler.
    kind:
        Which ``ConditionSet`` field the axis controls
        (:class:`ThermoAxisKind`).
    values:
        Explicit grid values in physical units (V, K, bar, pH units, bar
        partial pressures or pressure ratios), or in ``log10(unit)`` units
        when ``log_scale`` is set.
    log_scale:
        Only meaningful for ``PRESSURE`` and ``CONCENTRATION`` axes: interpret
        ``values`` as ``log10(P/bar)`` (or ``log10(ratio)``) and project
        ``P = 10**value`` (CatMAP ``logPressure``).
    species:
        For ``CONCENTRATION`` axes: the gas species whose partial pressure
        (bar) the axis value controls. Exactly one of ``species`` /
        ``ratio_pair`` must be set on a concentration axis.
    ratio_pair:
        For ``CONCENTRATION`` axes: ``(species_a, species_b)`` such that the
        axis value ``r`` means ``P_a / P_b = r`` (e.g. ``("CO2_g", "CO_g")``,
        CatMAP's colon-separated first descriptor). The partial pressures are
        split from the template's total gas partial-pressure budget.
    """

    name: str
    kind: ThermoAxisKind
    values: tuple[float, ...]
    log_scale: bool = False
    species: str | None = None
    ratio_pair: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise SchemaValidationError("thermo axis name must be a non-empty string")
        object.__setattr__(self, "name", str(self.name).strip())
        values = tuple(float(value) for value in self.values)
        if not values:
            raise SchemaValidationError(f"thermo axis {self.name!r} must define at least one value")
        object.__setattr__(self, "values", values)
        if self.species is not None:
            object.__setattr__(self, "species", str(self.species).strip())
            if not self.species:
                raise SchemaValidationError(
                    f"thermo axis {self.name!r}: species must be a non-empty name"
                )
        if self.ratio_pair is not None:
            pair = tuple(str(item).strip() for item in self.ratio_pair)
            if len(pair) != 2 or any(not item for item in pair) or pair[0] == pair[1]:
                raise SchemaValidationError(
                    f"thermo axis {self.name!r}: ratio_pair must be two distinct species names"
                )
            object.__setattr__(self, "ratio_pair", pair)
        if self.kind is not ThermoAxisKind.CONCENTRATION and (
            self.species is not None or self.ratio_pair is not None
        ):
            raise SchemaValidationError(
                f"thermo axis {self.name!r}: species/ratio_pair are only valid "
                "for concentration axes"
            )
        if self.kind is ThermoAxisKind.CONCENTRATION and (self.species is None) == (
            self.ratio_pair is None
        ):
            raise SchemaValidationError(
                f"concentration axis {self.name!r} must define exactly one of "
                "species or ratio_pair"
            )
        if self.log_scale and self.kind not in {
            ThermoAxisKind.PRESSURE,
            ThermoAxisKind.CONCENTRATION,
        }:
            raise SchemaValidationError(
                f"thermo axis {self.name!r}: log_scale is only supported for "
                "pressure and concentration axes"
            )
        if self.kind is ThermoAxisKind.TEMPERATURE and any(value <= 0.0 for value in values):
            raise SchemaValidationError(f"temperature axis {self.name!r} values must be > 0 K")
        if (
            self.kind is ThermoAxisKind.PRESSURE
            and not self.log_scale
            and any(value <= 0.0 for value in values)
        ):
            raise SchemaValidationError(f"pressure axis {self.name!r} values must be > 0 bar")
        if (
            self.kind is ThermoAxisKind.CONCENTRATION
            and not self.log_scale
            and any(value <= 0.0 for value in values)
        ):
            raise SchemaValidationError(
                f"concentration axis {self.name!r} values must be > 0 "
                "(partial pressures in bar or pressure ratios)"
            )

    @classmethod
    def linear(
        cls,
        name: str,
        kind: ThermoAxisKind,
        min_value: float,
        max_value: float,
        n_points: int,
        *,
        species: str | None = None,
        ratio_pair: tuple[str, str] | None = None,
    ) -> ThermoAxis:
        """Build an axis with ``n_points`` linearly spaced values in physical units."""

        n = int(n_points)
        if n < 1:
            raise SchemaValidationError(f"thermo axis {name!r} n_points must be >= 1")
        return cls(
            name=name,
            kind=kind,
            values=tuple(np.linspace(float(min_value), float(max_value), n).tolist()),
            species=species,
            ratio_pair=ratio_pair,
        )

    @classmethod
    def log_spaced(
        cls,
        name: str,
        kind: ThermoAxisKind,
        min_value: float,
        max_value: float,
        n_points: int,
        *,
        species: str | None = None,
        ratio_pair: tuple[str, str] | None = None,
    ) -> ThermoAxis:
        """Build an axis with ``n_points`` log10-spaced values in physical units.

        ``min_value``/``max_value`` are physical units (e.g. bar) and must be
        positive; the resulting axis keeps ``log_scale=False`` so projected
        values stay in physical units.
        """

        n = int(n_points)
        if n < 1:
            raise SchemaValidationError(f"thermo axis {name!r} n_points must be >= 1")
        if float(min_value) <= 0.0 or float(max_value) <= 0.0:
            raise SchemaValidationError(
                f"log-spaced thermo axis {name!r} requires positive min/max in physical units"
            )
        return cls(
            name=name,
            kind=kind,
            values=tuple(np.geomspace(float(min_value), float(max_value), n).tolist()),
            species=species,
            ratio_pair=ratio_pair,
        )


class ThermoDescriptorScaler:
    """Map thermodynamic descriptor axes onto canonical problem changes.

    CatMAP-aligned analog of ``ThermodynamicScaler`` for HetKin canonical
    problems: each descriptor point is projected into a ``ProblemDefinition``
    whose ``ConditionSet`` carries the swept thermodynamic state while the
    energetics (``ParameterSet``) stay constant.

    Parameters
    ----------
    template:
        Mean-field ``ProblemDefinition`` whose ``conditions`` must be a concrete
        ``ConditionSet``; it is cloned at every grid point.
    axes:
        One or more :class:`ThermoAxis` definitions (single-axis scans and
        multi-axis Cartesian grids, e.g. ``voltage x temperature``, are both
        supported).
    """

    def __init__(
        self,
        *,
        template: ProblemDefinition,
        axes: Sequence[ThermoAxis],
    ) -> None:
        self.template = template
        if template.solver.family is not SolverFamily.MEANFIELD:
            raise SchemaValidationError(
                "ThermoDescriptorScaler requires a mean-field template problem"
            )
        if not isinstance(template.conditions, ConditionSet):
            raise SchemaValidationError(
                "ThermoDescriptorScaler requires concrete ConditionSet conditions "
                "(ExperimentGrid templates are not supported)"
            )
        axis_tuple = tuple(axes)
        if not axis_tuple:
            raise SchemaValidationError("ThermoDescriptorScaler requires at least one axis")
        names = [axis.name for axis in axis_tuple]
        if len(set(names)) != len(names):
            raise SchemaValidationError("thermo descriptor axis names must be unique")
        self._validate_concentration_axes(axis_tuple, template)
        self.axes = axis_tuple

    def _validate_concentration_axes(
        self,
        axes: tuple[ThermoAxis, ...],
        template: ProblemDefinition,
    ) -> None:
        """Validate concentration axes against the template's gas state.

        Per-species partial pressures are applied through
        ``ConditionSet.species_activities``, which the compile pipeline only
        honors for species present in ``gas_mole_fractions``; referencing any
        other species would silently have no effect.
        """

        conditions = template.conditions
        assert isinstance(conditions, ConditionSet)  # guarded in __init__
        species_by_name = template.chemistry.species_by_name
        mole_fractions = conditions.gas_mole_fractions
        for axis in axes:
            if axis.kind is not ThermoAxisKind.CONCENTRATION:
                continue
            referenced: tuple[str, ...]
            if axis.species is not None:
                referenced = (axis.species,)
            elif axis.ratio_pair is not None:
                referenced = axis.ratio_pair
            else:  # pragma: no cover - guarded in ThermoAxis.__post_init__
                raise SchemaValidationError(
                    f"concentration axis {axis.name!r} must define species or ratio_pair"
                )
            for species_name in referenced:
                definition = species_by_name.get(species_name)
                if definition is None:
                    raise SchemaValidationError(
                        f"concentration axis {axis.name!r} references unknown species "
                        f"{species_name!r}"
                    )
                if definition.phase is not SpeciesPhase.GAS:
                    raise SchemaValidationError(
                        f"concentration axis {axis.name!r} species {species_name!r} "
                        "must be a gas-phase species"
                    )
                if species_name not in mole_fractions:
                    raise SchemaValidationError(
                        f"concentration axis {axis.name!r} species {species_name!r} must "
                        "appear in template conditions.gas_mole_fractions"
                    )

    @property
    def descriptor_names(self) -> tuple[str, ...]:
        """Axis labels in grid order (first axis outermost)."""

        return tuple(axis.name for axis in self.axes)

    def grid_points(self) -> list[dict[str, object]]:
        """Materialize the Cartesian grid as canonical descriptor points.

        Points are emitted row-major (the first axis varies slowest), matching
        ``descriptor_points_from_metadata`` and ``DescriptorSweep.run``.
        """

        axis_values = [axis.values for axis in self.axes]
        points: list[dict[str, object]] = []

        def walk(axis_index: int, indices: list[int], prefix: list[float]) -> None:
            if axis_index == len(self.axes):
                vector = tuple(prefix)
                points.append(
                    {
                        "index": len(points),
                        "grid_index": list(indices),
                        "label": None,
                        "descriptor_vector": list(vector),
                        "descriptor_values": {
                            name: vector[i] for i, name in enumerate(self.descriptor_names)
                        },
                    }
                )
                return
            for value_index, value in enumerate(axis_values[axis_index]):
                walk(axis_index + 1, indices + [value_index], prefix + [float(value)])

        walk(0, [], [])
        return points

    def project(self, descriptor_values: Mapping[str, object]) -> ProblemDefinition:
        """Project one descriptor point onto a new canonical ``ProblemDefinition``.

        The projected problem keeps the template's chemistry and energetics
        (CatMAP: ``get_electronic_energies`` is a constant) and only replaces the
        ``ConditionSet`` fields controlled by the axes. The point is also
        recorded under ``metadata.descriptor_batch`` with the
        ``canonical_condition_override`` runtime projection so the compiled
        execution contract can reflect it.
        """

        if not isinstance(descriptor_values, Mapping):
            raise SchemaValidationError("descriptor point must be a mapping of axis name -> value")
        values = {str(name): _coerce_float(value) for name, value in descriptor_values.items()}
        missing = [name for name in self.descriptor_names if name not in values]
        if missing:
            raise SchemaValidationError(f"descriptor point is missing values for {missing!r}")

        conditions = self.template.conditions
        if not isinstance(conditions, ConditionSet):  # pragma: no cover - guarded in __init__
            raise SchemaValidationError(
                "thermo projection requires concrete ConditionSet conditions"
            )
        fields = {
            "temperature_k": conditions.temperature_k,
            "total_pressure_bar": conditions.total_pressure_bar,
            "potential_v": conditions.potential_v,
            "ph": conditions.ph,
        }
        species_activities: dict[str, float] = dict(conditions.species_activities)
        for axis in self.axes:
            raw = values[axis.name]
            if axis.kind is ThermoAxisKind.VOLTAGE:
                fields["potential_v"] = raw
            elif axis.kind is ThermoAxisKind.TEMPERATURE:
                fields["temperature_k"] = raw
            elif axis.kind is ThermoAxisKind.PRESSURE:
                fields["total_pressure_bar"] = (10.0**raw) if axis.log_scale else raw
            elif axis.kind is ThermoAxisKind.CONCENTRATION:
                species_activities.update(_concentration_pressure_overrides(axis, raw, conditions))
            else:
                fields["ph"] = raw

        raw_temperature = fields["temperature_k"]
        raw_pressure = fields["total_pressure_bar"]
        raw_potential = fields["potential_v"]
        raw_ph = fields["ph"]
        # ConditionSet guarantees temperature_k and total_pressure_bar are always floats.
        assert raw_temperature is not None and raw_pressure is not None
        projected_conditions = ConditionSet(
            temperature_k=float(raw_temperature),
            total_pressure_bar=float(raw_pressure),
            gas_mole_fractions=dict(conditions.gas_mole_fractions),
            species_activities=species_activities,
            potential_v=None if raw_potential is None else float(raw_potential),
            ph=None if raw_ph is None else float(raw_ph),
            metadata=dict(conditions.metadata),
        )
        metadata = dict(self.template.metadata)
        metadata["descriptor_batch"] = {
            "point": self._point_map_for(values),
            "runtime_projection": "canonical_condition_override",
            "notes": [
                "Thermodynamic descriptor point lowered into canonical ConditionSet "
                "fields (voltage/temperature/pressure/pH/concentration species partial "
                "pressures); energetics are unchanged."
            ],
        }
        return dataclasses.replace(
            self.template, conditions=projected_conditions, metadata=metadata
        )

    def canonical_map(self) -> dict[str, object]:
        """Serialize the axis definitions into a plain canonical mapping."""

        return {
            "descriptor_names": list(self.descriptor_names),
            "descriptor_axes": [
                {
                    "name": axis.name,
                    "kind": axis.kind.value,
                    "values": list(axis.values),
                    "log_scale": axis.log_scale,
                    "species": axis.species,
                    "ratio_pair": None if axis.ratio_pair is None else list(axis.ratio_pair),
                }
                for axis in self.axes
            ],
            "point_count": len(self.grid_points()),
            "runtime_projection": "canonical_condition_override",
        }

    def _point_map_for(self, values: Mapping[str, float]) -> dict[str, object]:
        for point in self.grid_points():
            if point["descriptor_values"] == values:
                return point
        return {
            "index": None,
            "grid_index": None,
            "label": None,
            "descriptor_vector": [values[name] for name in self.descriptor_names],
            "descriptor_values": dict(values),
        }


def _coerce_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"expected numeric descriptor value, got {value!r}") from exc


def _concentration_pressure_overrides(
    axis: ThermoAxis,
    raw: float,
    conditions: ConditionSet,
) -> dict[str, float]:
    """Convert one concentration-axis value into per-species partial pressures.

    Plain species axis: the axis value (bar, or ``10**value`` on a log axis)
    becomes that species' partial pressure and every other gas keeps its
    template partial pressure. Ratio axis: ``ratio_pair=(a, b)`` with value
    ``r`` satisfies ``P_a / P_b = r`` while ``P_a + P_b`` equals the template's
    total gas partial-pressure budget (mirroring ``_compile_gas_partial_pressures``:
    mole fraction times total pressure, then ``species_activities`` overrides);
    other gases again keep their template partial pressures.
    """

    if axis.species is not None:
        pressure = (10.0**raw) if axis.log_scale else raw
        if pressure <= 0.0:
            raise SchemaValidationError(
                f"concentration axis {axis.name!r} values must be > 0 " "(partial pressures in bar)"
            )
        return {axis.species: float(pressure)}
    pair = axis.ratio_pair
    if pair is None:  # pragma: no cover - guarded in ThermoAxis.__post_init__
        raise SchemaValidationError(
            f"concentration axis {axis.name!r} must define species or ratio_pair"
        )
    ratio = (10.0**raw) if axis.log_scale else raw
    if ratio <= 0.0:
        raise SchemaValidationError(f"concentration ratio axis {axis.name!r} values must be > 0")
    budget = _template_gas_pressure_budget(conditions)
    first_pressure = budget * ratio / (1.0 + ratio)
    second_pressure = budget / (1.0 + ratio)
    return {pair[0]: float(first_pressure), pair[1]: float(second_pressure)}


def _template_gas_pressure_budget(conditions: ConditionSet) -> float:
    """Sum of the template's gas partial pressures (compile-compatible semantics)."""

    pressures = {
        species: fraction * conditions.total_pressure_bar
        for species, fraction in conditions.gas_mole_fractions.items()
    }
    for species, activity in conditions.species_activities.items():
        if species in pressures:
            pressures[species] = activity
    return float(sum(pressures.values()))


__all__ = [
    "ThermoAxis",
    "ThermoAxisKind",
    "ThermoDescriptorScaler",
]
