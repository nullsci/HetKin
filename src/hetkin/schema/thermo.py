#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical thermo and kinetics parameter schema.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from hetkin.core.electrochem_kinetics import (
    coerce_kinetics_model,
    double_layer_stark_shift,
)

from .validation import (
    SchemaValidationError,
    copy_mapping_str_float,
    copy_metadata,
    copy_string_mapping,
    ensure_closed_interval,
    ensure_finite,
    ensure_integer,
    ensure_non_empty_name,
    ensure_non_negative,
    ensure_positive,
    ensure_unique_names,
)


@dataclass(frozen=True, slots=True)
class ThermoSource:
    """Structured thermo record lookup source.

    The current public source contract is intentionally narrow:

    - ``kind="registry"`` resolves a species from the unified thermo registry
    - user-supplied override records remain file-backed through ``override_file``
    - ``source_kind`` selects ``auto``, ``shomate``, or ``janaf`` record-backed runtime data
    """

    kind: str = "registry"
    species: str | None = None
    source_kind: str = "auto"
    allow_fallback: bool = True
    override_file: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_kind = ensure_non_empty_name("thermo source kind", self.kind).lower()
        if normalized_kind != "registry":
            raise SchemaValidationError(
                f"unsupported thermo source kind {self.kind!r}; current support is registry only"
            )
        object.__setattr__(self, "kind", normalized_kind)
        if self.species is None:
            raise SchemaValidationError("registry thermo source requires a species reference")
        object.__setattr__(
            self,
            "species",
            ensure_non_empty_name("thermo source species", self.species),
        )
        object.__setattr__(
            self,
            "source_kind",
            _normalize_thermo_source_kind(self.source_kind),
        )
        object.__setattr__(
            self,
            "allow_fallback",
            _coerce_bool(self.allow_fallback, field_name="thermo source allow_fallback"),
        )
        if self.override_file is not None:
            object.__setattr__(self, "override_file", str(self.override_file).strip() or None)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="thermo source metadata"),
        )


def _validate_frequency_sequence(
    value: object,
    *,
    field_name: str,
) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise SchemaValidationError(f"{field_name} must be a list or tuple")
    for index, frequency in enumerate(value):
        ensure_positive(frequency, field_name=f"{field_name}[{index}]")


@dataclass(frozen=True, slots=True)
class ThermoEvaluator:
    """Structured runtime thermo evaluator contract.

    ``model`` selects the runtime evaluator shape while ``source`` optionally
    binds the evaluator to one record from the unified thermo registry.

    The current public evaluator boundary is:

    - inline evaluators: ``frozen``, ``zero_point``, ``harmonic_adsorbate``,
      ``ideal_gas``, ``shomate_gas``, ``hindered_adsorbate``,
      ``fixed_entropy_gas``, ``fixed_entropy_adsorbate``
    - source-backed evaluator: ``thermo_db`` from
      ``ThermoSource(kind="registry")``

    ``fixed_entropy_gas`` / ``fixed_entropy_adsorbate`` implement the reference
    ``fixed_entropy`` mode: the free energy correction is linear in
    temperature, ``G(T) = E_ref + ZPE - S*T``.  Their ``parameters`` support
    ``entropy_ev_per_k`` (default 0.002 eV/K; the reference implementation uses
    0.00135 eV/K for
    H2_g), ``zero_point_energy_ev`` (explicit ZPE), and ``frequencies_cm1``
    (ZPE computed as 0.5 * sum(h*nu) when ``zero_point_energy_ev`` is absent).
    """

    model: str = "frozen"
    parameters: dict[str, object] = field(default_factory=dict)
    source: ThermoSource | None = None
    temperature_k: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", ensure_non_empty_name("thermo model", self.model).lower())
        if self.temperature_k is not None:
            object.__setattr__(
                self,
                "temperature_k",
                ensure_positive(self.temperature_k, field_name="thermo evaluator temperature_k"),
            )
        if self.source is not None and not isinstance(self.source, ThermoSource):
            if not isinstance(self.source, Mapping):
                raise SchemaValidationError(
                    "thermo evaluator source must be a ThermoSource or mapping"
                )
            object.__setattr__(self, "source", ThermoSource(**dict(self.source)))
        parameters = copy_metadata(self.parameters, field_name="thermo evaluator parameters")
        frequency_keys = {
            "zero_point": ("frequencies_cm1",),
            "harmonic_adsorbate": ("frequencies_cm1",),
            "ideal_gas": ("frequencies_cm1",),
            "fixed_entropy_gas": ("frequencies_cm1",),
            "fixed_entropy_adsorbate": ("frequencies_cm1",),
            "hindered_adsorbate": ("vib_frequencies_cm1",),
        }
        for key in frequency_keys.get(self.model, ()):
            if key in parameters:
                _validate_frequency_sequence(
                    parameters[key], field_name=f"thermo evaluator {self.model}.{key}"
                )
        finite_keys = {
            "entropy_ev_per_k",
            "zero_point_energy_ev",
            "mass_amu",
            "inertia_amu_ang2",
            "trans_barrier_ev",
            "rot_barrier_ev",
            "site_area_ang2",
            "temperature_min_k",
            "temperature_max_k",
        }
        for key in finite_keys.intersection(parameters):
            value = parameters[key]
            if value is not None:
                ensure_finite(value, field_name=f"thermo evaluator {self.model}.{key}")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="thermo evaluator metadata"),
        )


@dataclass(frozen=True, slots=True)
class SpeciesThermo:
    """Thermodynamic parameters for a single species in canonical eV units.

    ``thermo`` is the structured runtime temperature-dependent evaluator contract.
    """

    species: str
    formation_energy_ev: float | None = None
    zero_point_energy_ev: float | None = None
    entropy_ev_per_k: float | None = None
    thermo: ThermoEvaluator | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "species", ensure_non_empty_name("species thermo", self.species))
        if self.formation_energy_ev is not None:
            object.__setattr__(
                self,
                "formation_energy_ev",
                ensure_finite(
                    self.formation_energy_ev,
                    field_name=f"formation_energy_ev for species {self.species!r}",
                ),
            )
        if self.zero_point_energy_ev is not None:
            object.__setattr__(
                self,
                "zero_point_energy_ev",
                ensure_non_negative(
                    self.zero_point_energy_ev,
                    field_name=f"zero_point_energy_ev for species {self.species!r}",
                ),
            )
        if self.entropy_ev_per_k is not None:
            object.__setattr__(
                self,
                "entropy_ev_per_k",
                ensure_finite(
                    self.entropy_ev_per_k,
                    field_name=f"entropy_ev_per_k for species {self.species!r}",
                ),
            )
        if self.thermo is not None:
            if isinstance(self.thermo, ThermoEvaluator):
                normalized_thermo = self.thermo
            elif isinstance(self.thermo, Mapping):
                normalized_thermo = ThermoEvaluator(**dict(self.thermo))
            else:
                raise SchemaValidationError(
                    f"species thermo {self.species!r} thermo must be a ThermoEvaluator or mapping"
                )
            object.__setattr__(self, "thermo", normalized_thermo)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(
                self.metadata, field_name=f"species thermo metadata for {self.species!r}"
            ),
        )


def _normalize_thermo_source_kind(value: object) -> str:
    normalized = ensure_non_empty_name("thermo source source_kind", str(value)).lower()
    if normalized.endswith("_gas"):
        normalized = normalized.removesuffix("_gas")
    if normalized not in {"auto", "shomate", "janaf", "nasa7"}:
        raise SchemaValidationError(
            f"unsupported thermo source source_kind {value!r}; "
            "expected 'auto', 'shomate', 'janaf', or 'nasa7'"
        )
    return normalized


def _coerce_bool(value: object, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise SchemaValidationError(f"{field_name} must be boolean-compatible")


#: Rate families the schema can express.  The compile stage turns each into a
#: compiled per-reaction rate function (see ``hetkin.core.rates``, which
#: mirrors this list as its runtime dispatch table).
SUPPORTED_RATE_FAMILIES: tuple[str, ...] = (
    "arrhenius",
    "coverage_dependent",
    "blowers_masel",
    "hertz_knudsen_desorption",
)

#: Policies for the runtime endergonic barrier floor ``max(Ea, dG)``:
#:
#: - ``auto`` (default): the post-review framework semantics.  Irreversible
#:   steps are evaluated exactly as written (``Ea``; the endergonic floor is
#:   **not** applied -- the Cantera convention for ``=>`` steps), and
#:   reversible steps whose reverse is closed by detailed balance
#:   (``reverse_barrier_ev=None``) use the smooth thermodynamic envelope
#:   ``tau*logsumexp(0, Ea/tau, dG/tau)`` with ``Ea_r = Ea_f - dG``.
#:   Reversible steps with explicit reverse kinetics keep their written
#:   barriers (imposing the closure would silently rewrite the user's
#:   equilibrium).  Reactions with an explicit transition-state scaling, BEP
#:   alpha, or Blowers-Masel family keep their own energy-consistent
#:   derivation (``auto`` defers to them).
#: - ``none``: explicit kinetic mode regardless of reversibility -- evaluate
#:   ``Ea`` as written, never floor.
#: - ``smooth_thermo``: thermodynamic-consistent smooth envelope in both
#:   directions with the reverse closed by detailed balance
#:   (``Ea_r = Ea_f - dG``); smooth, so no ``max`` kink at ``Ea = dG`` (see
#:   ``hetkin.core.thermo.BARRIER_SMOOTH_TAU_EV``).
#: - ``legacy``: the pre-review hard floor ``max(0, Ea, dG)`` in the forward
#:   direction and the corresponding derived reverse.  **Backward-compat
#:   only, not recommended**: it truncates the barrier of endergonic
#:   irreversible steps (raising their free-energy floor above the tabulated
#:   ``Ea``), which no upstream kinetics code (e.g. Cantera) does.
SUPPORTED_BARRIER_FLOOR_POLICIES: tuple[str, ...] = (
    "auto",
    "none",
    "smooth_thermo",
    "legacy",
)


@dataclass(frozen=True, slots=True)
class ReactionKinetics:
    """Forward/reverse kinetic parameters for one reaction.

    When *sticking_coefficient* is set the reaction is treated as a sticking
    adsorption step.  At compile time the sticking coefficient is converted
    to an Arrhenius-equivalent prefactor and temperature exponent via
    :func:`hetkin.core.sticking.sticking_prefactor_and_exponent`.

    *mass_amu* is required when *sticking_coefficient* is provided.  The
    site density is resolved from the mechanism ``SiteDef`` entries or falls
    back to the default Pt(111) value (2.49e-5 mol/m^2).

    The optional *rate_family* field selects the compiled rate family
    (default ``"arrhenius"``; see :data:`SUPPORTED_RATE_FAMILIES`).
    ``coverage_dependent`` adds per-species coverage dependence with the
    ``a/E/m`` coverage convention:

    .. math::

        k = A\\,T^b \\exp\\left(-\\frac{E_a + \\sum_k E_k \\theta_k}{R T}\\right)
            \\prod_k 10^{a_k \\theta_k}\\, \\theta_k^{m_k}

    with ``coverage_barrier_ev`` = ``E_k``, ``coverage_alpha`` = ``a_k`` and
    ``coverage_exponent`` = ``m_k`` keyed by surface species name.
    ``blowers_masel`` scales the activation energy with the reaction enthalpy
    (``barrier_ev`` is the intrinsic barrier ``E0``;
    ``blowers_masel_bond_energy_ev`` optionally overrides the bond
    dissociation energy ``w``, defaulting to ``2 * E0``).
    ``hertz_knudsen_desorption`` uses the statistically consistent
    gas-kinetic desorption pre-factor (``mass_amu``, ``desorption_theta_rot_k``
    and ``desorption_symmetry_number`` parameterise the pre-factor;
    ``barrier_ev`` is the desorption barrier).

    Setting a family-specific field while ``rate_family`` does not select the
    matching family is a schema error (fields are never silently ignored).

    *forward_orders* carries explicit forward kinetic orders (Cantera
    ``Reaction.orders``): a mapping of species name to the exponent that
    species' activity takes in the **forward** rate law.  Cantera's
    definition is replicated exactly:

    - the **forward** rate of progress is
      ``k_f * prod_i a_i**forward_orders_i`` with the orders defaulting to
      the reactant stoichiometric coefficients for species not listed;
    - the **reverse** rate of progress always uses the *product*
      stoichiometric coefficients (Cantera derives ``k_r = k_f / K_eq`` and
      keeps the reverse law mass-action), which is what the runtime's
      detailed-balance reverse path already implements.

    Species absent from the mapping keep their stoichiometric exponent, so
    an empty ``forward_orders`` mapping is exactly the legacy mass-action
    behaviour.  The meanfield runtime evaluates the order exponents from the
    surface/site coverage vector, so orders on gas-phase species are
    rejected at compile time (see
    :func:`hetkin.core.rates.compile_rate_families`).

    *barrier_floor_policy* selects the runtime endergonic barrier-floor
    treatment (see :data:`SUPPORTED_BARRIER_FLOOR_POLICIES`).  The default
    ``"auto"`` implements the post-review semantics: irreversible steps are
    evaluated exactly as written and balance-closed reversible steps get the
    smooth thermodynamic envelope with an exact detailed-balance reverse
    (reversible steps with explicit reverse kinetics keep their written
    barriers); ``"legacy"`` (backward-compat only, not recommended) restores
    the historical hard ``max(Ea, dG)`` floor.
    """

    reaction: str
    barrier_ev: float
    prefactor: float = 1.0e13
    reverse_barrier_ev: float | None = None
    reverse_prefactor: float | None = None
    temperature_exponent: float = 0.0
    model: str = "arrhenius"
    sticking_coefficient: float | None = None
    motz_wise: bool = False
    mass_amu: float | None = None
    site_density_mol_m2: float | None = None
    rate_family: str = "arrhenius"
    coverage_barrier_ev: dict[str, float] = field(default_factory=dict)
    coverage_alpha: dict[str, float] = field(default_factory=dict)
    coverage_exponent: dict[str, float] = field(default_factory=dict)
    forward_orders: dict[str, float] = field(default_factory=dict)
    barrier_floor_policy: str = "auto"
    blowers_masel_bond_energy_ev: float | None = None
    desorption_theta_rot_k: float | None = None
    desorption_symmetry_number: float = 1.0
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reaction", ensure_non_empty_name("reaction kinetics", self.reaction)
        )
        # Barriers may be negative: thermodynamics-consistent lowering of
        # reference-tool models (e.g. CatMAP transition-state scaling) can
        # produce a negative barrier for one direction of a barrierless step
        # (Ea = G_TS - G_state < 0).  The runtime evaluates
        # ``A * T**b * exp(-Ea / kT)`` directly, so negative barriers are
        # well-defined; they represent a super-TST rate for that direction.
        object.__setattr__(
            self,
            "barrier_ev",
            ensure_finite(
                self.barrier_ev,
                field_name=f"barrier_ev for reaction {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self,
            "prefactor",
            ensure_positive(self.prefactor, field_name=f"prefactor for reaction {self.reaction!r}"),
        )
        if self.reverse_barrier_ev is not None:
            object.__setattr__(
                self,
                "reverse_barrier_ev",
                ensure_finite(
                    self.reverse_barrier_ev,
                    field_name=f"reverse_barrier_ev for reaction {self.reaction!r}",
                ),
            )
        if self.reverse_prefactor is not None:
            object.__setattr__(
                self,
                "reverse_prefactor",
                ensure_positive(
                    self.reverse_prefactor,
                    field_name=f"reverse_prefactor for reaction {self.reaction!r}",
                ),
            )
        if self.sticking_coefficient is not None:
            object.__setattr__(
                self,
                "sticking_coefficient",
                ensure_closed_interval(
                    self.sticking_coefficient,
                    field_name=f"sticking_coefficient for reaction {self.reaction!r}",
                    lower=0.0,
                    upper=1.0,
                ),
            )
            if self.mass_amu is None:
                raise SchemaValidationError(
                    f"mass_amu is required when sticking_coefficient is set "
                    f"for reaction {self.reaction!r}"
                )
            object.__setattr__(
                self,
                "mass_amu",
                ensure_positive(
                    self.mass_amu,
                    field_name=f"mass_amu for reaction {self.reaction!r}",
                ),
            )
        if self.site_density_mol_m2 is not None:
            object.__setattr__(
                self,
                "site_density_mol_m2",
                ensure_positive(
                    self.site_density_mol_m2,
                    field_name=f"site_density_mol_m2 for reaction {self.reaction!r}",
                ),
            )
        if self.mass_amu is not None:
            object.__setattr__(
                self,
                "mass_amu",
                ensure_positive(
                    self.mass_amu,
                    field_name=f"mass_amu for reaction {self.reaction!r}",
                ),
            )
        object.__setattr__(
            self,
            "temperature_exponent",
            ensure_finite(
                self.temperature_exponent,
                field_name=f"temperature_exponent for reaction {self.reaction!r}",
            ),
        )
        object.__setattr__(self, "model", ensure_non_empty_name("kinetic model", self.model))
        object.__setattr__(
            self,
            "desorption_symmetry_number",
            ensure_positive(
                self.desorption_symmetry_number,
                field_name=f"desorption_symmetry_number for reaction {self.reaction!r}",
            ),
        )
        family = ensure_non_empty_name("kinetic rate family", self.rate_family).lower()
        if family not in SUPPORTED_RATE_FAMILIES:
            raise SchemaValidationError(
                f"unsupported rate_family {self.rate_family!r} for reaction "
                f"{self.reaction!r}; expected one of {SUPPORTED_RATE_FAMILIES}"
            )
        object.__setattr__(self, "rate_family", family)
        policy = ensure_non_empty_name("barrier floor policy", self.barrier_floor_policy).lower()
        if policy not in SUPPORTED_BARRIER_FLOOR_POLICIES:
            raise SchemaValidationError(
                f"unsupported barrier_floor_policy {self.barrier_floor_policy!r} for "
                f"reaction {self.reaction!r}; expected one of "
                f"{SUPPORTED_BARRIER_FLOOR_POLICIES}"
            )
        object.__setattr__(self, "barrier_floor_policy", policy)
        if policy == "smooth_thermo" and self.reverse_barrier_ev is not None:
            raise SchemaValidationError(
                f"reaction {self.reaction!r} sets barrier_floor_policy="
                "'smooth_thermo' together with an explicit reverse_barrier_ev; the "
                "smooth envelope closes the reverse direction by detailed balance "
                "(Ea_r = Ea_f - dG), so an explicit reverse barrier conflicts"
            )
        object.__setattr__(
            self,
            "coverage_barrier_ev",
            copy_mapping_str_float(
                self.coverage_barrier_ev,
                field_name=f"coverage_barrier_ev for reaction {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self,
            "coverage_alpha",
            copy_mapping_str_float(
                self.coverage_alpha,
                field_name=f"coverage_alpha for reaction {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self,
            "coverage_exponent",
            copy_mapping_str_float(
                self.coverage_exponent,
                field_name=f"coverage_exponent for reaction {self.reaction!r}",
            ),
        )
        for species_name, exponent_value in self.coverage_exponent.items():
            if exponent_value < 0.0:
                raise SchemaValidationError(
                    f"coverage_exponent for species {species_name!r} in reaction "
                    f"{self.reaction!r} must be non-negative, got {exponent_value!r}"
                )
        object.__setattr__(
            self,
            "forward_orders",
            copy_mapping_str_float(
                self.forward_orders,
                field_name=f"forward_orders for reaction {self.reaction!r}",
            ),
        )
        for species_name, order_value in self.forward_orders.items():
            if order_value < 0.0:
                raise SchemaValidationError(
                    f"forward_orders for species {species_name!r} in reaction "
                    f"{self.reaction!r} must be non-negative, got {order_value!r}"
                )
        if family != "coverage_dependent" and (
            self.coverage_barrier_ev or self.coverage_alpha or self.coverage_exponent
        ):
            raise SchemaValidationError(
                f"coverage_barrier_ev/coverage_alpha/coverage_exponent for reaction "
                f"{self.reaction!r} require rate_family='coverage_dependent', "
                f"got {family!r}"
            )
        if self.blowers_masel_bond_energy_ev is not None:
            object.__setattr__(
                self,
                "blowers_masel_bond_energy_ev",
                ensure_positive(
                    self.blowers_masel_bond_energy_ev,
                    field_name=f"blowers_masel_bond_energy_ev for reaction {self.reaction!r}",
                ),
            )
            if family != "blowers_masel":
                raise SchemaValidationError(
                    f"blowers_masel_bond_energy_ev for reaction {self.reaction!r} "
                    f"requires rate_family='blowers_masel', got {family!r}"
                )
        if self.desorption_theta_rot_k is not None:
            object.__setattr__(
                self,
                "desorption_theta_rot_k",
                ensure_positive(
                    self.desorption_theta_rot_k,
                    field_name=f"desorption_theta_rot_k for reaction {self.reaction!r}",
                ),
            )
            if family != "hertz_knudsen_desorption":
                raise SchemaValidationError(
                    f"desorption_theta_rot_k for reaction {self.reaction!r} requires "
                    f"rate_family='hertz_knudsen_desorption', got {family!r}"
                )
        if family == "hertz_knudsen_desorption":
            if self.desorption_theta_rot_k is None:
                raise SchemaValidationError(
                    f"desorption_theta_rot_k is required for rate_family="
                    f"'hertz_knudsen_desorption' reaction {self.reaction!r}"
                )
            if self.mass_amu is None:
                raise SchemaValidationError(
                    f"mass_amu is required for rate_family='hertz_knudsen_desorption' "
                    f"reaction {self.reaction!r}"
                )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(
                self.metadata, field_name=f"reaction kinetics metadata for {self.reaction!r}"
            ),
        )


@dataclass(frozen=True, slots=True)
class ElectrochemAdjustment:
    """Electrochemical adjustment attached to a reaction-level kinetic entry."""

    reaction: str
    electrons_transferred: int
    symmetry_factor: float = 0.5
    reference: str = "CHE"
    metadata: dict[str, object] = field(default_factory=dict)
    protons_transferred: int | None = None
    kinetics_model: Literal["butler_volmer", "marcus", "marcus_hush_chidsey"] = "butler_volmer"
    reorganization_energy_ev: float | None = None
    transition_state_dipole_debye: float = 0.0
    transition_state_polarizability_debye_per_v: float = 0.0
    pzc_v: float = 0.0
    double_layer_thickness_angstrom: float = 1.0

    @property
    def effective_protons_transferred(self) -> int:
        """Return explicit ``protons_transferred`` or default concerted ``electrons_transferred``."""
        return (
            self.electrons_transferred
            if self.protons_transferred is None
            else int(self.protons_transferred)
        )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reaction", ensure_non_empty_name("electrochem reaction", self.reaction)
        )
        electrons = ensure_integer(
            self.electrons_transferred,
            field_name=f"electrons_transferred for reaction {self.reaction!r}",
        )
        protons: int | None = (
            None
            if self.protons_transferred is None
            else ensure_integer(
                self.protons_transferred,
                field_name=f"protons_transferred for reaction {self.reaction!r}",
            )
        )
        if electrons == 0 and (protons is None or protons == 0):
            raise SchemaValidationError(
                f"electrons_transferred for reaction {self.reaction!r} must be non-zero "
                "unless protons_transferred is non-zero"
            )
        try:
            kinetics_model = coerce_kinetics_model(self.kinetics_model)
        except ValueError as exc:
            raise SchemaValidationError(str(exc)) from exc
        reorg: float | None = (
            None
            if self.reorganization_energy_ev is None
            else ensure_positive(
                self.reorganization_energy_ev,
                field_name=f"reorganization_energy_ev for reaction {self.reaction!r}",
            )
        )
        if kinetics_model in {"marcus", "marcus_hush_chidsey"} and reorg is None:
            raise SchemaValidationError(
                f"reorganization_energy_ev is required for reaction {self.reaction!r} "
                f"with kinetics_model={kinetics_model!r}"
            )
        object.__setattr__(self, "electrons_transferred", electrons)
        object.__setattr__(self, "protons_transferred", protons)
        object.__setattr__(self, "kinetics_model", kinetics_model)
        object.__setattr__(self, "reorganization_energy_ev", reorg)
        object.__setattr__(
            self,
            "transition_state_dipole_debye",
            ensure_finite(
                self.transition_state_dipole_debye,
                field_name=f"transition_state_dipole_debye for {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self,
            "transition_state_polarizability_debye_per_v",
            ensure_finite(
                self.transition_state_polarizability_debye_per_v,
                field_name=f"transition_state_polarizability_debye_per_v for {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self,
            "pzc_v",
            ensure_finite(self.pzc_v, field_name=f"pzc_v for {self.reaction!r}"),
        )
        object.__setattr__(
            self,
            "double_layer_thickness_angstrom",
            ensure_positive(
                self.double_layer_thickness_angstrom,
                field_name=f"double_layer_thickness_angstrom for {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self,
            "symmetry_factor",
            ensure_closed_interval(
                self.symmetry_factor,
                field_name=f"symmetry_factor for reaction {self.reaction!r}",
            ),
        )
        object.__setattr__(
            self, "reference", ensure_non_empty_name("electrochem reference", self.reference)
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name=f"electrochem metadata for {self.reaction!r}"),
        )


_ALLOWED_TS_ENERGY_BASES = ("free_energy", "electronic")


@dataclass(frozen=True, slots=True)
class TransitionStateScaling:
    """Explicit transition-state energy scaling for one reaction.

    The scaling is expressed directly in canonical species coordinates:

    ``E_TS = sum(coeff_i * E_species_i) + offset_ev``

    When ``energy_basis == "free_energy"`` (default), ``E_species_i`` uses the
    runtime thermo-corrected free energies ``G_i(T) = E_raw_i + G_corr_i(T)``.
    When ``energy_basis == "electronic"``, ``E_species_i`` uses the baseline raw
    formation/electronic energies ``E_raw_i`` decoupled from dynamic gas or
    adsorbate free-energy corrections.
    """

    reaction: str
    coefficients: dict[str, float]
    offset_ev: float = 0.0
    energy_basis: Literal["free_energy", "electronic"] = "free_energy"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reaction",
            ensure_non_empty_name("transition state scaling reaction", self.reaction),
        )
        coefficients = copy_mapping_str_float(
            self.coefficients,
            field_name=f"transition state scaling coefficients for {self.reaction!r}",
        )
        if not coefficients:
            raise SchemaValidationError(
                f"transition state scaling for reaction {self.reaction!r} must define at least one coefficient"
            )
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(
            self,
            "offset_ev",
            ensure_finite(
                self.offset_ev,
                field_name=f"transition state scaling offset for {self.reaction!r}",
            ),
        )
        energy_basis = str(self.energy_basis).strip().lower()
        if energy_basis not in _ALLOWED_TS_ENERGY_BASES:
            raise SchemaValidationError(
                f"transition state scaling energy_basis for {self.reaction!r} must be one of "
                f"{_ALLOWED_TS_ENERGY_BASES}; got {self.energy_basis!r}"
            )
        object.__setattr__(self, "energy_basis", energy_basis)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(
                self.metadata,
                field_name=f"transition state scaling metadata for {self.reaction!r}",
            ),
        )


_DEBYE_FIELD_TO_EV = 0.2081943  # 1 Debye * 1 V/Å → eV (at 1 Å double-layer thickness)


@dataclass(frozen=True, slots=True)
class DoubleLayerCorrection:
    """Electrochemical double-layer (Stark-tuning) correction for one species.

    The free-energy correction at electrode potential ``U`` is:

    ``ΔG = dipole_debye × (α_DL / d_DL) × (U - U_PZC)  +  0.5 × polarizability_debye_per_v × ((U - U_PZC) / d_DL)²``

    where ``α_DL = 0.2081943 eV V⁻¹ Debye⁻¹`` (1 Å double-layer thickness).

    Positive ``dipole_debye`` stabilises the species at negative potentials.
    """

    species: str
    dipole_debye: float = 0.0
    polarizability_debye_per_v: float = 0.0
    pzc_v: float = 0.0
    double_layer_thickness_angstrom: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "species", ensure_non_empty_name("double-layer species", self.species)
        )
        object.__setattr__(
            self,
            "dipole_debye",
            ensure_finite(self.dipole_debye, field_name=f"dipole_debye for {self.species!r}"),
        )
        object.__setattr__(
            self,
            "polarizability_debye_per_v",
            ensure_finite(
                self.polarizability_debye_per_v,
                field_name=f"polarizability_debye_per_v for {self.species!r}",
            ),
        )
        object.__setattr__(
            self,
            "pzc_v",
            ensure_finite(self.pzc_v, field_name=f"pzc_v for {self.species!r}"),
        )
        object.__setattr__(
            self,
            "double_layer_thickness_angstrom",
            ensure_positive(
                self.double_layer_thickness_angstrom,
                field_name=f"double_layer_thickness_angstrom for {self.species!r}",
            ),
        )

    def correction_ev(self, potential_v: Any) -> Any:
        """Compute ΔG in eV at the given electrode potential (V vs. SHE)."""
        return double_layer_stark_shift(
            potential_v,
            dipole_debye=self.dipole_debye,
            polarizability_debye_per_v=self.polarizability_debye_per_v,
            pzc_v=self.pzc_v,
            double_layer_thickness_angstrom=self.double_layer_thickness_angstrom,
        )


@dataclass(frozen=True, slots=True)
class HBondCorrection:
    """Fixed hydrogen-bond solvation correction for one surface species (eV).

    Applied as a rigid shift to the species adsorption energy regardless of
    reaction conditions. Typical literature defaults include OH* ≈ -0.50 eV and
    OOH* ≈ -0.40 eV (see project examples for usage).
    """

    species: str
    correction_ev: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "species", ensure_non_empty_name("H-bond species", self.species))
        object.__setattr__(
            self,
            "correction_ev",
            ensure_finite(self.correction_ev, field_name=f"H-bond correction for {self.species!r}"),
        )


@dataclass(frozen=True, slots=True)
class ParameterSet:
    """Canonical thermo/kinetics bundle shared by solver front-ends."""

    name: str
    species_thermo: tuple[SpeciesThermo, ...] = ()
    reaction_kinetics: tuple[ReactionKinetics, ...] = ()
    electrochem: tuple[ElectrochemAdjustment, ...] = ()
    transition_state_scaling: tuple[TransitionStateScaling, ...] = ()
    double_layer: tuple[DoubleLayerCorrection, ...] = ()
    hbond_corrections: tuple[HBondCorrection, ...] = ()
    provenance: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("parameter set", self.name))
        species_thermo = tuple(self.species_thermo)
        reaction_kinetics = tuple(self.reaction_kinetics)
        electrochem = tuple(self.electrochem)
        transition_state_scaling = tuple(self.transition_state_scaling)
        double_layer = tuple(self.double_layer)
        hbond_corrections = tuple(self.hbond_corrections)
        ensure_unique_names("species thermo", (item.species for item in species_thermo))
        ensure_unique_names("reaction kinetics", (item.reaction for item in reaction_kinetics))
        ensure_unique_names("electrochem reaction", (item.reaction for item in electrochem))
        ensure_unique_names(
            "transition state scaling reaction",
            (item.reaction for item in transition_state_scaling),
        )
        object.__setattr__(self, "species_thermo", species_thermo)
        object.__setattr__(self, "reaction_kinetics", reaction_kinetics)
        object.__setattr__(self, "electrochem", electrochem)
        object.__setattr__(self, "transition_state_scaling", transition_state_scaling)
        object.__setattr__(self, "double_layer", double_layer)
        object.__setattr__(self, "hbond_corrections", hbond_corrections)
        object.__setattr__(
            self,
            "provenance",
            copy_string_mapping(self.provenance, field_name="parameter provenance"),
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name=f"parameter metadata for {self.name!r}"),
        )
