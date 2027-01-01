"""Compiled event descriptors for the production lattice KMC kernels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, TypeAlias

import numpy as np

from hetkin.core.units import K_B_EV

SpeciesCode: TypeAlias = int


class EventType(str, Enum):
    """Supported static and dynamic lattice event classes."""

    ADSORPTION = "adsorption"
    DESORPTION = "desorption"
    REACTION = "reaction"
    DIFFUSION = "diffusion"
    SITE_TYPE_TRANSITION = "site_type_transition"
    PHASE_NUCLEATION = "phase_nucleation"
    PHASE_GROWTH = "phase_growth"
    DEFECT_CREATION = "defect_creation"
    DEFECT_HEALING = "defect_healing"
    SUBSURFACE_INSERTION = "subsurface_insertion"
    SUBSURFACE_REMOVAL = "subsurface_removal"


def local_detailed_balance_barriers(
    intrinsic_barrier_ev: float,
    delta_g_ev: float,
    alpha: float = 0.5,
) -> tuple[float, float]:
    """Return forward/reverse barriers with ``G_f‡ - G_r‡ = delta_g``.

    ``alpha=0.5`` gives symmetric barrier splitting.  Effective barriers are
    not clipped: retaining their difference exactly is what enforces local
    detailed balance for every ``delta_g``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    forward = float(intrinsic_barrier_ev) + alpha * float(delta_g_ev)
    reverse = float(intrinsic_barrier_ev) - (1.0 - alpha) * float(delta_g_ev)
    return forward, reverse


@dataclass(frozen=True, slots=True)
class EventDescriptor:
    """One event template anchored to one or every lattice site.

    Offsets are flat periodic site offsets relative to ``anchor_site``.  When
    ``anchor_site`` is ``None`` the catalog instantiates the template at every
    site.  ``None`` in a reactant requirement is a wildcard; ``None`` in a
    product field means the corresponding state component is unchanged.
    Explicit adsorbates, vacancies, defects, site types, and subsurface species
    are all represented in the state rather than inferred from an event name.
    """

    event_type: EventType
    pattern_offsets: tuple[int, ...]
    reactant_species: tuple[SpeciesCode | None, ...]
    product_species: tuple[SpeciesCode | None, ...]
    rate_parameter_id: int
    pattern_id: str = ""
    anchor_site: int | None = None
    affected_offsets: tuple[int, ...] | None = None
    dependency_offsets: tuple[int, ...] | None = None
    required_site_types: tuple[int | None, ...] = ()
    product_site_types: tuple[int | None, ...] = ()
    required_defects: tuple[bool | None, ...] = ()
    product_defects: tuple[bool | None, ...] = ()
    required_subsurface: tuple[SpeciesCode | None, ...] = ()
    product_subsurface: tuple[SpeciesCode | None, ...] = ()
    prefactor: float = 1.0
    intrinsic_barrier_ev: float = 0.0
    delta_g_ev: float = 0.0
    barrier_split: float = 0.5
    direction: int = 1
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_type", EventType(self.event_type))
        width = len(self.pattern_offsets)
        if width == 0:
            raise ValueError("pattern_offsets must not be empty")
        if len(self.reactant_species) != width or len(self.product_species) != width:
            raise ValueError("species fields must match pattern_offsets length")
        for name in (
            "required_site_types",
            "product_site_types",
            "required_defects",
            "product_defects",
            "required_subsurface",
            "product_subsurface",
        ):
            value = getattr(self, name)
            if value and len(value) != width:
                raise ValueError(f"{name} must be empty or match pattern_offsets length")
        if self.affected_offsets is not None:
            mutated_offsets = {
                offset
                for position, offset in enumerate(self.pattern_offsets)
                if any(
                    field and field[position] is not None
                    for field in (
                        self.product_species,
                        self.product_site_types,
                        self.product_defects,
                        self.product_subsurface,
                    )
                )
            }
            missing_offsets = mutated_offsets - set(self.affected_offsets)
            if missing_offsets:
                raise ValueError(
                    "affected_offsets must include every product-mutated pattern offset; "
                    f"missing {sorted(missing_offsets)}"
                )
        if self.rate_parameter_id < 0:
            raise ValueError("rate_parameter_id must be non-negative")
        if self.prefactor < 0.0 or not math.isfinite(self.prefactor):
            raise ValueError("prefactor must be finite and non-negative")
        if self.intrinsic_barrier_ev < 0.0:
            raise ValueError("intrinsic_barrier_ev must be non-negative")
        if not 0.0 <= self.barrier_split <= 1.0:
            raise ValueError("barrier_split must lie in [0, 1]")
        if self.direction not in {-1, 1}:
            raise ValueError("direction must be +1 (forward) or -1 (reverse)")

    @property
    def activation_barrier_ev(self) -> float:
        """Barrier after local detailed-balance splitting."""
        forward, reverse = local_detailed_balance_barriers(
            self.intrinsic_barrier_ev,
            self.delta_g_ev,
            self.barrier_split,
        )
        return forward if self.direction == 1 else reverse

    def validate_conservation(
        self,
        species_compositions: Mapping[SpeciesCode, Mapping[str, int]],
    ) -> None:
        """Check element conservation across the reactant -> product pattern.

        ``species_compositions`` maps a species code to its element counts
        (for example ``{0: {}, 1: {"O": 1, "Pt": 1}}``).  Positions whose
        product field is ``None`` are unchanged and skipped; a wildcard
        (``None``) reactant requirement makes the balance unverifiable and
        raises.  Open-system events (adsorption / desorption bring atoms in
        or out of the pattern) legitimately fail this check: call it only
        for closed diffusion / reaction descriptors, where an imbalance
        means the descriptor silently leaks or invents atoms.
        """

        totals: dict[str, tuple[int, int]] = {}
        for reactant, product in zip(self.reactant_species, self.product_species, strict=True):
            if product is None:
                continue  # position unchanged: carries over identically
            if reactant is None:
                raise ValueError(
                    f"event {self.label or self.pattern_id!r}: wildcard reactant "
                    "requirements make element conservation unverifiable"
                )
            for side, code in (("reactant", reactant), ("product", product)):
                composition = species_compositions.get(code)
                if composition is None:
                    raise ValueError(
                        f"event {self.label or self.pattern_id!r}: no composition "
                        f"provided for species code {code}"
                    )
                for element, count in composition.items():
                    reactant_count, product_count = totals.get(element, (0, 0))
                    if side == "reactant":
                        totals[element] = (reactant_count + count, product_count)
                    else:
                        totals[element] = (reactant_count, product_count + count)
        for element, (reactant_count, product_count) in sorted(totals.items()):
            if reactant_count != product_count:
                raise ValueError(
                    f"event {self.label or self.pattern_id!r}: element {element!r} "
                    f"is not conserved (reactants {reactant_count} != products "
                    f"{product_count}); if this is an intentional open-system "
                    "event, skip conservation validation"
                )


class LatticeState:
    """Explicit state consumed by both production-kernel backends."""

    species: np.ndarray
    site_types: np.ndarray
    defects: np.ndarray
    subsurface: np.ndarray

    def __init__(
        self,
        species: np.ndarray,
        site_types: np.ndarray | None = None,
        defects: np.ndarray | None = None,
        subsurface: np.ndarray | None = None,
    ) -> None:
        self.species = np.asarray(species, dtype=np.int32).copy()
        if self.species.ndim != 1:
            raise ValueError("species must be one-dimensional")
        size = self.species.size
        self.site_types = (
            np.zeros(size, dtype=np.int32)
            if site_types is None
            else np.asarray(site_types, dtype=np.int32).copy()
        )
        self.defects = (
            np.zeros(size, dtype=np.bool_)
            if defects is None
            else np.asarray(defects, dtype=np.bool_).copy()
        )
        self.subsurface = (
            np.full(size, -1, dtype=np.int32)
            if subsurface is None
            else np.asarray(subsurface, dtype=np.int32).copy()
        )
        for values in (self.site_types, self.defects, self.subsurface):
            if values.shape != (size,):
                raise ValueError(
                    "all lattice state arrays must have the same one-dimensional shape"
                )

    def copy(self) -> LatticeState:
        """Return a deep state copy."""
        return LatticeState(
            self.species.copy(),
            self.site_types.copy(),
            self.defects.copy(),
            self.subsurface.copy(),
        )


class EventCatalog:
    """Precomputed concrete event instances for a periodic flat lattice."""

    def __init__(self, n_sites: int, descriptors: tuple[EventDescriptor, ...]) -> None:
        if n_sites < 1:
            raise ValueError("n_sites must be >= 1")
        self.n_sites = int(n_sites)
        concrete: list[tuple[EventDescriptor, int]] = []
        for descriptor in descriptors:
            anchors = (
                range(self.n_sites)
                if descriptor.anchor_site is None
                else (int(descriptor.anchor_site),)
            )
            for anchor in anchors:
                if anchor < 0 or anchor >= self.n_sites:
                    raise ValueError("anchor_site is outside the lattice")
                concrete.append((descriptor, anchor))
        if not concrete:
            raise ValueError("an event catalog must contain at least one event")

        self.descriptors = tuple(descriptor for descriptor, _ in concrete)
        self.anchor_sites = np.asarray([anchor for _, anchor in concrete], dtype=np.int32)
        self.event_types = tuple(descriptor.event_type for descriptor, _ in concrete)
        self.pattern_ids = tuple(descriptor.pattern_id for descriptor, _ in concrete)
        self.rate_parameter_ids = np.asarray(
            [descriptor.rate_parameter_id for descriptor, _ in concrete], dtype=np.int32
        )
        self.pattern_offsets = tuple(descriptor.pattern_offsets for descriptor, _ in concrete)
        self.event_sites = tuple(
            self._resolve(anchor, descriptor.pattern_offsets) for descriptor, anchor in concrete
        )
        self.affected_sites = tuple(
            self._resolve(anchor, self._affected_offsets(descriptor))
            for descriptor, anchor in concrete
        )
        self.dependency_sites = tuple(
            self._resolve(anchor, descriptor.dependency_offsets or descriptor.pattern_offsets)
            for descriptor, anchor in concrete
        )

    @classmethod
    def from_descriptors(
        cls,
        n_sites: int,
        descriptors: list[EventDescriptor] | tuple[EventDescriptor, ...],
    ) -> EventCatalog:
        """Compile descriptors into concrete periodic event instances."""
        return cls(n_sites, tuple(descriptors))

    def __len__(self) -> int:
        return len(self.descriptors)

    def propensity(
        self,
        event_index: int,
        state: LatticeState,
        rate_parameters: np.ndarray,
        temperature_k: float,
    ) -> float:
        """Evaluate one event propensity."""
        descriptor = self.descriptors[event_index]
        if not self.is_enabled(event_index, state):
            return 0.0
        parameters = np.asarray(rate_parameters, dtype=np.float64)
        parameter_id = descriptor.rate_parameter_id
        if parameter_id >= parameters.size:
            raise IndexError("rate_parameter_id is outside rate_parameters")
        parameter = float(parameters[parameter_id])
        if parameter < 0.0 or not math.isfinite(parameter):
            raise ValueError("rate parameters must be finite and non-negative")
        if temperature_k <= 0.0:
            raise ValueError("temperature_k must be positive")
        thermal = math.exp(-descriptor.activation_barrier_ev / (K_B_EV * temperature_k))
        return descriptor.prefactor * parameter * thermal

    def is_enabled(self, event_index: int, state: LatticeState) -> bool:
        """Return whether all species and dynamic-site requirements match."""
        descriptor = self.descriptors[event_index]
        sites = self.event_sites[event_index]
        fields = (
            (descriptor.reactant_species, state.species),
            (descriptor.required_site_types, state.site_types),
            (descriptor.required_defects, state.defects),
            (descriptor.required_subsurface, state.subsurface),
        )
        for requirements, values in fields:
            if not requirements:
                continue
            for site, required in zip(sites, requirements, strict=True):
                if required is not None and values[site] != required:
                    return False
        return True

    def apply(self, event_index: int, state: LatticeState) -> tuple[int, ...]:
        """Apply one enabled event and return sites whose explicit state changed."""
        if not self.is_enabled(event_index, state):
            raise ValueError("cannot apply a disabled event")
        descriptor = self.descriptors[event_index]
        sites = self.event_sites[event_index]
        changed: set[int] = set()
        products = (
            (descriptor.product_species, state.species),
            (descriptor.product_site_types, state.site_types),
            (descriptor.product_defects, state.defects),
            (descriptor.product_subsurface, state.subsurface),
        )
        for values_to_set, values in products:
            if not values_to_set:
                continue
            for site, product in zip(sites, values_to_set, strict=True):
                if product is not None and values[site] != product:
                    values[site] = product
                    changed.add(site)
        return tuple(sorted(changed))

    def _resolve(self, anchor: int, offsets: tuple[int, ...]) -> tuple[int, ...]:
        return tuple((anchor + int(offset)) % self.n_sites for offset in offsets)

    @staticmethod
    def _affected_offsets(descriptor: EventDescriptor) -> tuple[int, ...]:
        if descriptor.affected_offsets is not None:
            return descriptor.affected_offsets
        affected: list[int] = []
        product_fields = (
            descriptor.product_species,
            descriptor.product_site_types,
            descriptor.product_defects,
            descriptor.product_subsurface,
        )
        for position, offset in enumerate(descriptor.pattern_offsets):
            if any(field and field[position] is not None for field in product_fields):
                affected.append(offset)
        return tuple(affected)


@dataclass(frozen=True, slots=True)
class EventCatalogBinding:
    """Bridge from one compiled canonical model to the catalog kernels.

    ``catalog`` materializes every one/two-site runtime event slot of the
    canonical model as one concrete anchored descriptor; ``rate_parameters``
    carries each slot's compiled base rate (gas factors and Arrhenius
    thermal folded at compile conditions) so ``prefactor=1, barrier=0``
    descriptors evaluate to the same per-slot propensity as the canonical
    kernel.  ``initial_state`` is the model's initialized state in the same
    species-code space; ``step_names`` maps each slot to its mechanism step
    name.
    """

    catalog: EventCatalog
    initial_state: LatticeState
    rate_parameters: np.ndarray
    step_names: tuple[str, ...]


def event_catalog_from_kmc(model: Any) -> EventCatalogBinding:
    """Materialize an :class:`EventCatalog` from a compiled ``EventDrivenKMC``.

    This is the truth-kernel bridge: the reference/numba catalog kernels can
    then run the *same* compiled model (same slot order, species codes, site
    types, and base rates) as the canonical JAX kernel.  Descriptors are
    anchored per concrete slot site, so the catalog's flat periodic offset
    resolution reproduces the exact neighbor pairing — including explicit
    bond graphs — without relying on ring-topology offsets.

    Three-or-more-site pattern-event mechanisms are out of scope and raise
    ``NotImplementedError``.
    """
    from hetkin.lattice.engine import EventDrivenKMC  # local: avoids import cycle

    if not isinstance(model, EventDrivenKMC):
        raise TypeError(f"expected a compiled EventDrivenKMC model, got {type(model).__name__}")
    if getattr(model, "_has_pattern_events", False):
        raise NotImplementedError(
            "pattern-event mechanisms (3+ site) cannot be bridged to the "
            "catalog kernels; only one/two-site slot mechanisms are supported"
        )
    slots = model.runtime_event_slots()
    n_sites = int(model.lattice.size)
    n_slots = int(slots.base_rates.size)
    if n_slots == 0:
        raise ValueError("the compiled model has no classic event slots")
    code_to_token = {
        int(code): str(token) for code, token in getattr(model, "_code_to_token", {}).items()
    }
    empty_code = next((code for code, token in code_to_token.items() if token == "*"), 0)
    mechanism = tuple(model.mechanism)
    lattice_type_codes = getattr(model.lattice, "site_type_codes", None)
    site_type_codes = (
        np.asarray(lattice_type_codes, dtype=np.int32)
        if lattice_type_codes is not None
        else np.zeros(n_sites, dtype=np.int32)
    )

    descriptors: list[EventDescriptor] = []
    step_names: list[str] = []
    for slot in range(n_slots):
        arity = int(slots.arity[slot])
        anchor = int(slots.site_a[slot])
        partner = int(slots.site_b[slot])
        reactant_a = int(slots.reactants[slot][0])
        product_a = int(slots.products[slot][0])
        req_type_a = int(slots.req_type_a[slot])
        step_index = int(slots.step_indices[slot])
        step = mechanism[step_index]
        if arity == 1:
            offsets: tuple[int, ...] = (0,)
            reactant_species: tuple[int | None, ...] = (reactant_a,)
            product_species: tuple[int | None, ...] = (
                (product_a,) if product_a != reactant_a else (None,)
            )
            required_site_types: tuple[int | None, ...] = (
                (req_type_a,) if req_type_a >= 0 else (None,)
            )
        else:
            reactant_b = int(slots.reactants[slot][1])
            product_b = int(slots.products[slot][1])
            req_type_b = int(slots.req_type_b[slot])
            offsets = (0, (partner - anchor) % n_sites)
            reactant_species = (reactant_a, reactant_b)
            product_species = tuple(
                product if product != reactant else None
                for product, reactant in zip(
                    (product_a, product_b), (reactant_a, reactant_b), strict=True
                )
            )
            required_site_types = tuple(
                requirement if requirement >= 0 else None
                for requirement in (req_type_a, req_type_b)
            )
        if bool(slots.diffusion[slot]):
            event_type = EventType.DIFFUSION
        elif getattr(step, "gas_reactants", ()):
            event_type = EventType.ADSORPTION
        elif getattr(step, "gas_products", ()):
            event_type = EventType.DESORPTION
        elif product_a == empty_code or reactant_a == empty_code:
            event_type = EventType.ADSORPTION if reactant_a == empty_code else EventType.DESORPTION
        else:
            event_type = EventType.REACTION
        step_name = str(getattr(step, "label", None) or f"step_{step_index}")
        step_names.append(step_name)
        descriptors.append(
            EventDescriptor(
                event_type=event_type,
                pattern_offsets=offsets,
                reactant_species=reactant_species,
                product_species=product_species,
                rate_parameter_id=slot,
                pattern_id=step_name,
                anchor_site=anchor,
                required_site_types=required_site_types,
                prefactor=1.0,
                intrinsic_barrier_ev=0.0,
                label=step_name,
            )
        )
    catalog = EventCatalog(n_sites, tuple(descriptors))
    initial_state = LatticeState(
        np.asarray(model._state, dtype=np.int32),
        site_types=site_type_codes,
    )
    rate_parameters = np.asarray(slots.base_rates, dtype=np.float64)
    return EventCatalogBinding(
        catalog=catalog,
        initial_state=initial_state,
        rate_parameters=rate_parameters,
        step_names=tuple(step_names),
    )


__all__ = [
    "EventCatalog",
    "EventCatalogBinding",
    "EventDescriptor",
    "EventType",
    "LatticeState",
    "SpeciesCode",
    "event_catalog_from_kmc",
    "local_detailed_balance_barriers",
]
