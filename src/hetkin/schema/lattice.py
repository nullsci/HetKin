#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical lattice schema definitions constrained to the current runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .validation import (
    SchemaValidationError,
    copy_mapping_str_float,
    copy_metadata,
    ensure_finite,
    ensure_non_empty_name,
    ensure_positive,
    ensure_unique_names,
)


@dataclass(frozen=True, slots=True)
class LatticeSiteTypeDef:
    """One inequivalent site type in a custom multi-site unit cell."""

    name: str
    fractional_coords: tuple[float, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("lattice site type", self.name))
        coords = tuple(
            ensure_finite(value, field_name=f"fractional_coords[{index}]")
            for index, value in enumerate(self.fractional_coords)
        )
        if len(coords) < 2 or len(coords) > 3:
            raise SchemaValidationError("lattice site fractional_coords must contain 2 or 3 values")
        object.__setattr__(self, "fractional_coords", coords)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(
                self.metadata,
                field_name=f"lattice site metadata for {self.name!r}",
            ),
        )


@dataclass(frozen=True, slots=True)
class ExplicitNeighborDef:
    """Explicit neighbor bond between two site types of a custom unit cell.

    ``left_site`` and ``right_site`` name site types of the parent
    :class:`LatticeModelDef`.  ``cell_offset`` is the integer unit-cell offset
    from the left site's cell to the right site's cell (one component per
    cell vector).  The runtime neighbor graph is the symmetric closure: the
    reverse bond (``right_site -> left_site`` at the negated offset) is
    implied and must not be declared again.

    Declaring explicit bonds replaces the distance-cutoff neighbor search
    entirely, which is the only faithful lowering for source formats that
    pair sites by cell offsets (e.g. kmcos ``coord_offset``).
    """

    left_site: str
    right_site: str
    cell_offset: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "left_site",
            ensure_non_empty_name("explicit neighbor left site", self.left_site),
        )
        object.__setattr__(
            self,
            "right_site",
            ensure_non_empty_name("explicit neighbor right site", self.right_site),
        )
        offset = tuple(self.cell_offset)
        if len(offset) < 1 or len(offset) > 3:
            raise SchemaValidationError("explicit neighbor cell_offset must contain 1 to 3 values")
        for index, value in enumerate(offset):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise SchemaValidationError(
                    f"explicit neighbor cell_offset[{index}] must be a finite integer"
                )
            if float(value) != int(value):
                raise SchemaValidationError(
                    f"explicit neighbor cell_offset[{index}] must be an integer cell offset"
                )
        object.__setattr__(self, "cell_offset", tuple(int(value) for value in offset))
        if self.left_site == self.right_site and not any(self.cell_offset):
            raise SchemaValidationError(
                "explicit neighbor bond must not be a same-site self loop "
                "(left_site == right_site with a zero cell_offset)"
            )


@dataclass(frozen=True, slots=True)
class PairInteractionDef:
    """Canonical pairwise lateral interaction supported by the runtime."""

    left_species: str
    right_species: str
    energy_ev: float
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "left_species",
            ensure_non_empty_name("pair interaction species", self.left_species),
        )
        object.__setattr__(
            self,
            "right_species",
            ensure_non_empty_name("pair interaction species", self.right_species),
        )
        object.__setattr__(
            self,
            "energy_ev",
            ensure_finite(self.energy_ev, field_name="pair interaction energy_ev"),
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="pair interaction metadata"),
        )


@dataclass(frozen=True, slots=True)
class ClusterTermDef:
    """Canonical lattice cluster term lowered into the runtime cluster expansion.

    The cluster graph is defined by ``species`` (one entry per node) and either

    - ``edges`` -- an explicit edge list ``(node_a, node_b, neighbor_shell)``
      describing an arbitrary (possibly asymmetric, mixed-shell, 3+ body or
      long-range) figure, or
    - ``edges=None`` (default) -- the legacy complete graph at
      ``neighbor_shell`` connecting every pair of nodes.

    ``neighbor_shell`` is ignored when ``edges`` is provided.  Both forms are
    accepted by the general cluster-expansion runtime
    (:class:`~hetkin.lattice.cluster_expansion.ClusterFigure`).
    """

    species: tuple[str, ...]
    site_types: tuple[str | None, ...] | None = None
    neighbor_shell: int = 1
    energy_ev: float = 0.0
    multiplicity: int = 1
    edges: tuple[tuple[int, int, int], ...] | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        species = tuple(
            ensure_non_empty_name("cluster term species", item) for item in self.species
        )
        if not species:
            raise SchemaValidationError("cluster term must contain at least one species")
        object.__setattr__(self, "species", species)
        if self.site_types is not None:
            site_types = tuple(
                None if item is None else ensure_non_empty_name("cluster term site type", item)
                for item in self.site_types
            )
            if len(site_types) != len(species):
                raise SchemaValidationError(
                    "cluster term site_types length must match cluster term species length"
                )
            object.__setattr__(self, "site_types", site_types)
        object.__setattr__(
            self,
            "neighbor_shell",
            int(ensure_positive(self.neighbor_shell, field_name="neighbor_shell")),
        )
        if self.edges is not None:
            edges = tuple(self.edges)
            n_species = len(species)
            for edge in edges:
                if len(edge) != 3:
                    raise SchemaValidationError(
                        "cluster term edges must be (node_a, node_b, neighbor_shell) triples"
                    )
                node_a, node_b, shell = (int(item) for item in edge)
                if node_a < 0 or node_a >= n_species or node_b < 0 or node_b >= n_species:
                    raise SchemaValidationError(
                        "cluster term edge node index out of range for species tuple"
                    )
                if node_a == node_b:
                    raise SchemaValidationError("cluster term edges must not be self loops")
                if shell < 1:
                    raise SchemaValidationError("cluster term edge neighbor_shell must be >= 1")
            object.__setattr__(self, "edges", edges)
        object.__setattr__(
            self,
            "multiplicity",
            int(ensure_positive(self.multiplicity, field_name="multiplicity")),
        )
        object.__setattr__(
            self,
            "energy_ev",
            ensure_finite(self.energy_ev, field_name="cluster term energy_ev"),
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="cluster term metadata"),
        )


@dataclass(frozen=True, slots=True)
class NanoparticleModelDef:
    """Canonical nanoparticle geometry definition for off-lattice KMC.

    Supported topologies:

    - ``"nanoparticle_icosahedron"`` -- Mackay icosahedron with ``n_shells``.
    - ``"nanoparticle_cuboctahedron"`` -- cuboctahedral nanoparticle with ``n_shells``.
    - ``"nanoparticle_custom"`` -- user-supplied Cartesian positions.
    """

    topology: str = "nanoparticle_icosahedron"
    n_shells: int | None = None
    bond_length_ang: float = 2.77
    neighbor_cutoff_ang: float | None = None
    positions: tuple[tuple[float, float, float], ...] | None = None
    site_type_labels: tuple[str, ...] | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    _NANOPARTICLE_TOPOLOGIES = frozenset(
        {
            "nanoparticle_icosahedron",
            "nanoparticle_cuboctahedron",
            "nanoparticle_custom",
        }
    )

    def __post_init__(self) -> None:
        topology = ensure_non_empty_name("nanoparticle topology", self.topology).lower()
        if topology not in self._NANOPARTICLE_TOPOLOGIES:
            raise SchemaValidationError(
                f"unsupported nanoparticle topology {self.topology!r}; "
                "expected nanoparticle_icosahedron, nanoparticle_cuboctahedron, "
                "or nanoparticle_custom"
            )
        object.__setattr__(self, "topology", topology)
        object.__setattr__(
            self,
            "bond_length_ang",
            ensure_positive(self.bond_length_ang, field_name="bond_length_ang"),
        )
        if topology in {"nanoparticle_icosahedron", "nanoparticle_cuboctahedron"}:
            if self.n_shells is None:
                raise SchemaValidationError(f"{topology} requires n_shells")
            if int(self.n_shells) < 1:
                raise SchemaValidationError("n_shells must be >= 1")
            object.__setattr__(self, "n_shells", int(self.n_shells))
        if topology == "nanoparticle_custom":
            if self.positions is None or len(self.positions) == 0:
                raise SchemaValidationError("nanoparticle_custom requires non-empty positions")
            positions = tuple(tuple(float(c) for c in pos) for pos in self.positions)
            for pos in positions:
                if len(pos) != 3:
                    raise SchemaValidationError(
                        "each nanoparticle position must have exactly 3 coordinates"
                    )
            object.__setattr__(self, "positions", positions)
            if self.neighbor_cutoff_ang is None:
                raise SchemaValidationError("nanoparticle_custom requires neighbor_cutoff_ang")
        if self.neighbor_cutoff_ang is not None:
            object.__setattr__(
                self,
                "neighbor_cutoff_ang",
                ensure_positive(self.neighbor_cutoff_ang, field_name="neighbor_cutoff_ang"),
            )
        if self.site_type_labels is not None:
            object.__setattr__(
                self,
                "site_type_labels",
                tuple(str(label) for label in self.site_type_labels),
            )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="nanoparticle metadata"),
        )


@dataclass(frozen=True, slots=True)
class LatticeModelDef:
    """Canonical lattice geometry and interaction bundle.

    Public support is intentionally narrow:

    - ``topology="rectangular"`` (2D or 3D), ``"hexagonal"``, ``"triangular"``,
      ``"simple_cubic"``, ``"fcc"``, or ``"bcc"`` for single-site periodic lattices
    - ``topology="custom"`` for periodic multi-site unit cells lowered into ``MultiSiteLattice``,
      with the neighbor graph either found by ``neighbor_cutoff_ang`` or declared exactly by
      ``explicit_neighbors`` (cell-offset bonds; cutoff and bonds are mutually exclusive)
    - ``topology`` starting with ``"nanoparticle_"`` for off-lattice nanoparticle geometries
    - explicit pairwise or general cluster interaction terms
    """

    topology: str = "rectangular"
    cell_vectors: tuple[tuple[float, ...], ...] | None = None
    site_types: tuple[LatticeSiteTypeDef, ...] = ()
    neighbor_cutoff_ang: float | None = None
    explicit_neighbors: tuple[ExplicitNeighborDef, ...] = ()
    lattice_constant_ang: float = 1.0
    pair_interactions: tuple[PairInteractionDef, ...] = ()
    cluster_terms: tuple[ClusterTermDef, ...] = ()
    nanoparticle: NanoparticleModelDef | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    _BUILTIN_TOPOLOGIES = frozenset(
        {
            "rectangular",
            "hexagonal",
            "triangular",
            "simple_cubic",
            "fcc",
            "bcc",
        }
    )

    _NANOPARTICLE_TOPOLOGIES = frozenset(
        {
            "nanoparticle_icosahedron",
            "nanoparticle_cuboctahedron",
            "nanoparticle_custom",
        }
    )

    def __post_init__(self) -> None:
        topology = ensure_non_empty_name("lattice topology", self.topology).lower()
        all_valid = self._BUILTIN_TOPOLOGIES | self._NANOPARTICLE_TOPOLOGIES | {"custom"}
        if topology not in all_valid:
            raise SchemaValidationError(
                f"unsupported lattice topology {self.topology!r}; "
                "expected rectangular, hexagonal, triangular, simple_cubic, "
                "fcc, bcc, custom, nanoparticle_icosahedron, "
                "nanoparticle_cuboctahedron, or nanoparticle_custom"
            )
        object.__setattr__(self, "topology", topology)
        object.__setattr__(
            self,
            "lattice_constant_ang",
            ensure_positive(self.lattice_constant_ang, field_name="lattice_constant_ang"),
        )
        object.__setattr__(self, "site_types", tuple(self.site_types))
        object.__setattr__(self, "pair_interactions", tuple(self.pair_interactions))
        object.__setattr__(self, "cluster_terms", tuple(self.cluster_terms))

        if topology in self._NANOPARTICLE_TOPOLOGIES:
            # Nanoparticle topologies: require a NanoparticleModelDef
            if self.nanoparticle is None:
                # Auto-create from topology name (requires metadata to carry params)
                object.__setattr__(
                    self,
                    "nanoparticle",
                    NanoparticleModelDef(topology=topology),
                )
            if self.cell_vectors is not None:
                raise SchemaValidationError(
                    f"{topology} lattice topology must not define custom cell_vectors"
                )
        elif topology == "custom":
            if self.cell_vectors is None:
                raise SchemaValidationError("custom lattice topology requires cell_vectors")
            vectors = tuple(tuple(float(item) for item in vector) for vector in self.cell_vectors)
            ndim = len(vectors)
            if ndim not in {2, 3}:
                raise SchemaValidationError("cell_vectors must contain exactly 2 or 3 vectors")
            spatial_dim = len(vectors[0])
            if any(len(vector) != spatial_dim for vector in vectors):
                raise SchemaValidationError("all cell_vectors must have the same dimensionality")
            if not self.site_types:
                raise SchemaValidationError(
                    "custom lattice topology requires at least one site type"
                )
            ensure_unique_names("lattice site type", (item.name for item in self.site_types))
            explicit_neighbors = tuple(self.explicit_neighbors)
            if explicit_neighbors:
                if self.neighbor_cutoff_ang is not None:
                    raise SchemaValidationError(
                        "custom lattice topology must not combine explicit_neighbors "
                        "with neighbor_cutoff_ang; the neighbor graph is either "
                        "declared by bonds or found by distance cutoff"
                    )
                site_names = {item.name for item in self.site_types}
                ndim = len(vectors)
                for bond in explicit_neighbors:
                    if bond.left_site not in site_names or bond.right_site not in site_names:
                        raise SchemaValidationError(
                            f"explicit neighbor bond {bond.left_site!r}-{bond.right_site!r} "
                            "references an unknown site type"
                        )
                    if len(bond.cell_offset) != ndim:
                        raise SchemaValidationError(
                            "explicit neighbor cell_offset length must match the "
                            "number of cell vectors"
                        )
                object.__setattr__(self, "explicit_neighbors", explicit_neighbors)
            else:
                if self.neighbor_cutoff_ang is None:
                    raise SchemaValidationError(
                        "custom lattice topology requires neighbor_cutoff_ang "
                        "or explicit_neighbors"
                    )
            object.__setattr__(self, "cell_vectors", vectors)
            object.__setattr__(
                self,
                "neighbor_cutoff_ang",
                (
                    ensure_positive(self.neighbor_cutoff_ang, field_name="neighbor_cutoff_ang")
                    if self.neighbor_cutoff_ang is not None
                    else None
                ),
            )
        else:
            if self.cell_vectors is not None:
                raise SchemaValidationError(
                    f"{topology} lattice topology must not define custom cell_vectors"
                )
            if self.neighbor_cutoff_ang is not None:
                raise SchemaValidationError(
                    f"{topology} lattice topology must not define neighbor_cutoff_ang"
                )
            if self.site_types:
                raise SchemaValidationError(
                    f"{topology} lattice topology must not define explicit custom site_types"
                )

        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="lattice metadata"),
        )


@dataclass(frozen=True, slots=True)
class TemperatureRampDef:
    """Time-dependent temperature schedule for TPD/TPR-style KMC runs.

    Two mutually exclusive forms are supported:

    - linear ramp: ``start_temperature`` with a constant ``heating_rate``
      (K/s, nonzero), optionally clamped at ``end_temperature``;
    - piecewise linear: ``times`` and ``temperatures`` breakpoints (both
      required, at least two points, strictly increasing times), which is
      the natural form for multi-ramp TPR programs.

    All temperature values are in Kelvin.  All fields are optional so the
    type is backward compatible with future extensions.
    """

    start_temperature: float | None = None
    heating_rate: float | None = None
    end_temperature: float | None = None
    start_time: float = 0.0
    times: tuple[float, ...] | None = None
    temperatures: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "start_time",
            ensure_finite(self.start_time, field_name="temperature ramp start_time"),
        )
        piecewise = self.times is not None or self.temperatures is not None
        linear = self.start_temperature is not None or self.heating_rate is not None
        if piecewise and linear:
            raise SchemaValidationError(
                "temperature ramp must be either a linear ramp "
                "(start_temperature + heating_rate) or a piecewise table "
                "(times + temperatures), not both"
            )
        if piecewise:
            if self.times is None or self.temperatures is None:
                raise SchemaValidationError(
                    "piecewise temperature ramp requires both times and temperatures"
                )
            times = tuple(
                ensure_finite(value, field_name=f"temperature ramp times[{index}]")
                for index, value in enumerate(self.times)
            )
            temps = tuple(
                ensure_positive(value, field_name=f"temperature ramp temperatures[{index}]")
                for index, value in enumerate(self.temperatures)
            )
            if len(times) < 2 or len(temps) != len(times):
                raise SchemaValidationError(
                    "piecewise temperature ramp needs at least two breakpoints "
                    "with times and temperatures of equal length"
                )
            if any(right <= left for left, right in zip(times, times[1:], strict=False)):
                raise SchemaValidationError("piecewise ramp times must be strictly increasing")
            if any(value <= 0.0 for value in temps):
                raise SchemaValidationError("piecewise ramp temperatures must be > 0")
            object.__setattr__(self, "times", times)
            object.__setattr__(self, "temperatures", temps)
            return
        if self.start_temperature is None or self.heating_rate is None:
            raise SchemaValidationError(
                "linear temperature ramp requires start_temperature and heating_rate"
            )
        object.__setattr__(
            self,
            "start_temperature",
            ensure_positive(self.start_temperature, field_name="start_temperature"),
        )
        object.__setattr__(
            self,
            "heating_rate",
            ensure_finite(self.heating_rate, field_name="heating_rate"),
        )
        if self.heating_rate == 0.0:
            raise SchemaValidationError("heating_rate must be nonzero")
        if self.end_temperature is not None:
            object.__setattr__(
                self,
                "end_temperature",
                ensure_positive(self.end_temperature, field_name="end_temperature"),
            )


@dataclass(frozen=True, slots=True)
class KMCRestartBudgetDef:
    """Run-control budget for restartable lattice KMC runs.

    All fields are optional: a field set to ``None`` imposes no limit.
    ``max_events`` bounds accepted KMC events, ``max_time`` bounds simulated
    time, ``max_wall_time_s`` bounds wall-clock time, and
    ``max_temperature`` stops a temperature-programmed run once the schedule
    temperature reaches the target.
    """

    max_events: int | None = None
    max_time: float | None = None
    max_wall_time_s: float | None = None
    max_temperature: float | None = None

    def __post_init__(self) -> None:
        if self.max_events is not None:
            if int(self.max_events) < 1:
                raise SchemaValidationError("max_events must be >= 1")
            object.__setattr__(self, "max_events", int(self.max_events))
        for name in ("max_time", "max_wall_time_s", "max_temperature"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    ensure_positive(value, field_name=name),
                )


@dataclass(frozen=True, slots=True)
class KMCCoverageSeedDef:
    """Coverage-targeted initial-state seeding for lattice KMC.

    ``coverage`` maps species tokens (surface species of the lattice
    mechanism) to target fractional coverages; the remainder of the lattice
    is left empty.  Multi-dentate species are seeded denticity-consistently.
    """

    coverage: dict[str, float]
    seed: int = 0

    def __post_init__(self) -> None:
        coverage = dict(copy_mapping_str_float(self.coverage, field_name="coverage seed species"))
        if not coverage:
            raise SchemaValidationError("coverage seed must name at least one species")
        total = 0.0
        for species, fraction in coverage.items():
            if not 0.0 <= fraction <= 1.0:
                raise SchemaValidationError(
                    f"coverage seed fraction for {species!r} must be in [0, 1]"
                )
            total += fraction
        if total > 1.0 + 1e-9:
            raise SchemaValidationError(f"coverage seed fractions sum to {total:.3f} > 1")
        object.__setattr__(self, "coverage", coverage)
        object.__setattr__(self, "seed", int(self.seed))


@dataclass(frozen=True, slots=True)
class KMCReportSchemeDef:
    """One report scheme for lattice KMC output recording.

    ``scheme`` is one of:

    - ``"event"`` -- record every ``interval`` KMC events (accepted steps),
    - ``"elemevent"`` -- record every ``interval`` elementary events of the
      filtered processes (all events when ``process_filter`` is ``None``),
    - ``"logtime"`` -- record at geometrically growing time gaps, starting
      with a gap of ``interval`` simulation-time units.

    ``process_filter`` restricts the reported per-process event counts (and,
    for the ``"elemevent"`` scheme, the elementary-event counter).
    ``species_filter`` restricts the coverage columns reported per sample.
    """

    scheme: str = "event"
    interval: float = 1.0
    process_filter: tuple[str, ...] | None = None
    species_filter: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        scheme = ensure_non_empty_name("report scheme", self.scheme).lower()
        if scheme not in {"event", "elemevent", "logtime"}:
            raise SchemaValidationError(
                f"unsupported report scheme {self.scheme!r}; "
                "expected event, elemevent, or logtime"
            )
        object.__setattr__(self, "scheme", scheme)
        interval = ensure_positive(self.interval, field_name="report interval")
        if scheme == "logtime" and interval <= 1.0:
            raise SchemaValidationError("logtime report interval must be > 1")
        object.__setattr__(self, "interval", interval)
        if self.process_filter is not None:
            object.__setattr__(
                self,
                "process_filter",
                tuple(
                    ensure_non_empty_name("report process", label) for label in self.process_filter
                ),
            )
        if self.species_filter is not None:
            object.__setattr__(
                self,
                "species_filter",
                tuple(
                    ensure_non_empty_name("report species", label) for label in self.species_filter
                ),
            )


@dataclass(frozen=True, slots=True)
class KMCRunSettingsDef:
    """Optional KMC run-control settings bundle (all fields optional).

    Carries the temperature ramp, restart budget, coverage seeding, and
    report schemes for a lattice KMC run.  Every field defaults to ``None``
    or an empty tuple so the type is backward compatible.
    """

    temperature_ramp: TemperatureRampDef | None = None
    restart_budget: KMCRestartBudgetDef | None = None
    coverage_seed: KMCCoverageSeedDef | None = None
    report_schemes: tuple[KMCReportSchemeDef, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "report_schemes", tuple(self.report_schemes))


__all__ = [
    "ClusterTermDef",
    "ExplicitNeighborDef",
    "KMCCoverageSeedDef",
    "KMCReportSchemeDef",
    "KMCRestartBudgetDef",
    "KMCRunSettingsDef",
    "LatticeModelDef",
    "LatticeSiteTypeDef",
    "NanoparticleModelDef",
    "PairInteractionDef",
    "TemperatureRampDef",
]
