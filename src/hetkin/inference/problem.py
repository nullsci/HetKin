"""The inference problem: fit model parameters to observed data.

An :class:`InferenceProblem` combines a mean-field model, an
:class:`~hetkin.inference.protocol.ExperimentProtocol`, an
:class:`~hetkin.observations.channels.ChannelObservationModel`, and observed data into a
single object that can:

* evaluate the **log-likelihood** of the data given a parameter vector (a
  diagonal Gaussian by default, or one of the six calibrated likelihood kinds
  from :mod:`hetkin.observations.likelihoods` via the ``likelihood`` argument),
* compute the **maximum-a-posteriori (MAP)** estimate (``hetkin fit`` /
  ``hetkin infer --method map``),
* approximate the **posterior** via a Laplace (Gaussian) approximation around
  the MAP (``hetkin infer --method posterior``), reporting joint parameter
  uncertainty rather than a single point fit, and
* draw **posterior samples** with Hamiltonian Monte Carlo or the no-U-turn
  sampler (``InferenceProblem.sample_posterior``).

The steady-state solve inside the likelihood is the *implicit-function-theorem*
differentiable steady state (see :mod:`hetkin.analysis.drc`): the coverage is
solved once at the reference point and the sensitivity is propagated in closed
form, so the gradient is exact and immune to Newton stalls of a traced solver.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

from hetkin.core import ThermoKineticParameters
from hetkin.core.linear_solve import solve_ift_linear
from hetkin.meanfield import MicrokineticModel
from hetkin.observations import likelihoods as _likelihoods
from hetkin.observations.channels import ChannelObservationModel

from .laplace import laplace_posterior
from .map_fit import optimize_map
from .mcmc import SamplingResult, sample_hmc, sample_nuts
from .protocol import ExperimentProtocol

_SLOT_RE = re.compile(r"^(?P<field>[a-z_]+)\[(?P<index>\d+)\]$")

# Fields of ThermoKineticParameters that can be estimated (per-reaction vectors).
_ESTIMABLE_FIELDS = (
    "prefactor_log",
    "base_activation_energy",
    "reverse_prefactor_log",
    "reverse_activation_energy",
    "reorganization_energy_ev",
)

# Thermodynamically consistent alias namespaces (first-class inference slots).
# These do not name ThermoKineticParameters fields directly; they resolve onto
# the state-function leaves so that detailed balance and the Wegscheider loop
# conditions hold by construction:
#
#   "adsorbate_free_energy[i]"  -> species_energies[i], adsorbate species only
#   "ts_intrinsic_latent[j]"    -> intrinsic_barrier_latent[j] (requires the
#                                  thermodynamic-consistent compile mode, where
#                                  the reverse direction is closed by detailed
#                                  balance)
#   "symmetric_interaction[m]"  -> m-th entry (row-major, diagonal included) of
#                                  the upper triangle of the symmetric
#                                  species_interaction matrix, written to both
#                                  [i, k] and [k, i]
_ADSORBATE_FREE_ENERGY_FIELD = "adsorbate_free_energy"
_TS_INTRINSIC_LATENT_FIELD = "ts_intrinsic_latent"
_SYMMETRIC_INTERACTION_FIELD = "symmetric_interaction"
_ALIAS_SLOT_FIELDS = (
    _ADSORBATE_FREE_ENERGY_FIELD,
    _TS_INTRINSIC_LATENT_FIELD,
    _SYMMETRIC_INTERACTION_FIELD,
)

# Kinetic slot groups used by the thermodynamic-consistency check. Freeing both
# sides of a reversible reaction independently breaks detailed balance.
_FORWARD_KINETIC_FIELDS = ("prefactor_log", "base_activation_energy")
_REVERSE_KINETIC_FIELDS = ("reverse_prefactor_log", "reverse_activation_energy")


class ThermodynamicConsistencyError(ValueError):
    """Raised when estimated slots break detailed balance / Wegscheider conditions.

    Declaring one-sided kinetic slots (``prefactor_log`` /
    ``base_activation_energy`` together with ``reverse_prefactor_log`` /
    ``reverse_activation_energy``) for the same reversible reaction frees both
    directions independently, which violates local detailed balance and the
    Wegscheider loop conditions.  Use the state-function slots
    (``adsorbate_free_energy[i]``, ``ts_intrinsic_latent[j]``) instead, or pass
    ``allow_inconsistent_kinetics=True`` to acknowledge the inconsistency.
    """


@dataclass(frozen=True)
class _ResolvedSlot:
    """One declared parameter slot resolved onto a parameter field.

    ``name`` keeps the declared (user-facing) slot name; ``field`` is the
    canonical :class:`ThermoKineticParameters` attribute.  ``write_indices`` /
    ``cotangent_indices`` are flat indices into the raveled field array: slot
    writes set *all* ``write_indices`` to the slot value (two entries for a
    symmetric-interaction slot), and the slot cotangent is the sum of the
    ``cotangent_indices`` entries of the pytree cotangent.  ``array_shape`` is
    the field shape, used to materialize a zero array for fields that are
    ``None`` on the base parameters (currently the symmetric interaction
    matrix).
    """

    name: str
    field: str
    write_indices: tuple[int, ...]
    cotangent_indices: tuple[int, ...]
    array_shape: tuple[int, ...]


def _parse_slot(slot: str) -> tuple[str, int]:
    match = _SLOT_RE.match(slot)
    if match is None:
        raise ValueError(f"parameter slot must look like 'field[index]', got {slot!r}")
    field_name = match.group("field")
    if field_name not in _ESTIMABLE_FIELDS:
        raise ValueError(
            f"estimable field must be one of {_ESTIMABLE_FIELDS}, got {field_name!r}"
        )
    return field_name, int(match.group("index"))


def _upper_triangle_entry(m: int, n: int) -> tuple[int, int]:
    """Decode row-major upper-triangle index ``m`` (diagonal included) of an
    ``n x n`` matrix to ``(i, k)`` with ``i <= k``."""
    if n < 1:
        raise ValueError("upper-triangle decode requires n >= 1")
    remaining = m
    for i in range(n):
        row_width = n - i
        if remaining < row_width:
            return i, i + remaining
        remaining -= row_width
    raise IndexError(f"upper-triangle index {m} out of range for n={n}")


def _network_adsorbate_indices(network: Any) -> tuple[int, ...]:
    """Indices of adsorbate (SURFACE-role, non-site) species in species order."""
    site_indices = set(getattr(network, "site_indices", ()) or ())
    if getattr(network, "site_index", -1) >= 0:
        site_indices.add(network.site_index)
    return tuple(idx for idx in network.surface_indices if idx not in site_indices)


def _resolve_slot_name(
    slot: str,
    base_parameters: ThermoKineticParameters,
    network: Any | None,
) -> _ResolvedSlot:
    """Resolve one declared slot name onto a canonical parameter field."""
    match = _SLOT_RE.match(slot)
    if match is None:
        raise ValueError(f"parameter slot must look like 'field[index]', got {slot!r}")
    field_name = match.group("field")
    index = int(match.group("index"))

    if field_name in _ESTIMABLE_FIELDS:
        array = getattr(base_parameters, field_name, None)
        if array is None:
            raise ValueError(f"slot {slot} is not active on this model (field is None)")
        shape = tuple(int(dim) for dim in array.shape)
        if index >= shape[0]:
            raise IndexError(f"slot {slot} out of range (size {shape[0]})")
        return _ResolvedSlot(
            name=slot,
            field=field_name,
            write_indices=(index,),
            cotangent_indices=(index,),
            array_shape=shape,
        )

    if field_name == _ADSORBATE_FREE_ENERGY_FIELD:
        if network is None:
            raise ValueError(
                f"slot {slot} requires the model network to resolve adsorbate indices"
            )
        adsorbate_indices = _network_adsorbate_indices(network)
        n_species = len(network.species_names)
        if index not in adsorbate_indices:
            raise ValueError(
                f"slot {slot} must address an adsorbate species; species index {index} "
                f"is not an adsorbate (adsorbate indices: {adsorbate_indices})"
            )
        return _ResolvedSlot(
            name=slot,
            field="species_energies",
            write_indices=(index,),
            cotangent_indices=(index,),
            array_shape=(n_species,),
        )

    if field_name == _TS_INTRINSIC_LATENT_FIELD:
        latent = getattr(base_parameters, "intrinsic_barrier_latent", None)
        if latent is None:
            raise ValueError(
                f"slot {slot} requires ThermoKineticParameters.intrinsic_barrier_latent; "
                "it is None (or the field is absent) in this build. Materialize the "
                "thermodynamic-consistent latent leaf (smoothmax(0, dG) + softplus "
                "forward barrier with detailed-balance closure) before declaring "
                "ts_intrinsic_latent slots."
            )
        shape = tuple(int(dim) for dim in latent.shape)
        if index >= shape[0]:
            raise IndexError(f"slot {slot} out of range (size {shape[0]})")
        return _ResolvedSlot(
            name=slot,
            field="intrinsic_barrier_latent",
            write_indices=(index,),
            cotangent_indices=(index,),
            array_shape=shape,
        )

    if field_name == _SYMMETRIC_INTERACTION_FIELD:
        if network is None:
            raise ValueError(
                f"slot {slot} requires the model network to determine the adsorbate count"
            )
        adsorbate_indices = _network_adsorbate_indices(network)
        n_ads = len(adsorbate_indices)
        n_species = len(network.species_names)
        size = n_ads * (n_ads + 1) // 2
        if index >= size:
            raise IndexError(
                f"slot {slot} out of range (upper triangle of the {n_ads}x{n_ads} "
                f"adsorbate block of the symmetric interaction matrix has {size} entries)"
            )
        i, k = _upper_triangle_entry(index, n_ads)
        row_i, row_k = int(adsorbate_indices[i]), int(adsorbate_indices[k])
        write = (row_i * n_species + row_k, row_k * n_species + row_i)
        # Off-diagonal slots move two independent matrix entries, so the
        # cotangent is the sum of both; a diagonal slot is a single entry and
        # must not be counted twice.
        cotangent = write if row_i != row_k else (row_i * n_species + row_k,)
        matrix = getattr(base_parameters, "species_interaction_matrix", None)
        if matrix is not None:
            shape = tuple(int(dim) for dim in matrix.shape)
            if shape != (n_species, n_species):
                raise ValueError(
                    f"slot {slot} expects a symmetric ({n_species}, {n_species}) "
                    f"species interaction matrix, found shape {shape}"
                )
            dense = np.asarray(matrix, dtype=float)
            if not np.allclose(dense, dense.T, atol=1.0e-12):
                raise ValueError(
                    f"slot {slot} requires a symmetric base species_interaction_matrix; "
                    "the configured matrix is not symmetric"
                )
        return _ResolvedSlot(
            name=slot,
            field="species_interaction_matrix",
            write_indices=write,
            cotangent_indices=cotangent,
            array_shape=(n_species, n_species),
        )

    raise ValueError(
        "estimable slot must be one of "
        f"{tuple(_ESTIMABLE_FIELDS) + _ALIAS_SLOT_FIELDS}, got {field_name!r}"
    )


def _parse_and_validate_slots(
    parameter_slots: tuple[str, ...],
    base_parameters: ThermoKineticParameters,
    *,
    network: Any | None = None,
    allow_inconsistent_kinetics: bool = False,
    owner_name: str = "InferenceProblem",
) -> tuple[_ResolvedSlot, ...]:
    slots = tuple(
        _resolve_slot_name(slot, base_parameters, network) for slot in parameter_slots
    )
    if not slots:
        raise ValueError(f"{owner_name} requires at least one parameter slot")
    _check_slot_thermodynamic_consistency(
        slots,
        base_parameters,
        network,
        allow_inconsistent_kinetics=allow_inconsistent_kinetics,
    )
    return slots


def _check_slot_thermodynamic_consistency(
    slots: tuple[_ResolvedSlot, ...],
    base_parameters: ThermoKineticParameters,
    network: Any | None,
    *,
    allow_inconsistent_kinetics: bool,
) -> None:
    """Warn/error when estimated slots break detailed balance on reversible steps.

    * freeing the forward and reverse kinetics of the same reversible reaction
      independently raises :class:`ThermodynamicConsistencyError` (both
      directions coupled to one transition state is what detailed balance
      forbids);
    * freeing any kinetic slot of a reversible reaction whose reverse barrier is
      *explicitly configured* decouples ``k_f / k_r`` from ``exp(-dG/kT)`` and
      emits a ``UserWarning`` (the consistent alternative is the derived
      detailed-balance closure with ``reverse_barrier_ev=None`` or the
      ``adsorbate_free_energy`` / ``ts_intrinsic_latent`` slots).
    """

    if network is None:
        return
    reversible_mask = np.asarray(network.reversible_mask, dtype=float)
    declared: dict[str, set[int]] = {}
    for slot in slots:
        declared.setdefault(slot.field, set()).add(slot.write_indices[0])

    reverse_energy = getattr(base_parameters, "reverse_activation_energy", None)
    reverse_energy = (
        None if reverse_energy is None else np.asarray(reverse_energy, dtype=float)
    )

    for reaction_index in range(int(reversible_mask.shape[0])):
        label = network.reaction_labels[reaction_index]
        latent_free = reaction_index in declared.get("intrinsic_barrier_latent", ())
        if reversible_mask[reaction_index] == 0.0:
            if latent_free:
                warnings.warn(
                    f"slot 'ts_intrinsic_latent[{reaction_index}]' targets irreversible "
                    f"reaction {label!r}; intrinsic_barrier_latent only governs reversible "
                    "reactions closed by detailed balance.",
                    UserWarning,
                    stacklevel=3,
                )
            continue
        forward_free = any(
            reaction_index in declared.get(field, ())
            for field in _FORWARD_KINETIC_FIELDS
        )
        reverse_free = any(
            reaction_index in declared.get(field, ())
            for field in _REVERSE_KINETIC_FIELDS
        )
        explicit_reverse = bool(
            reverse_energy is not None
            and reaction_index < reverse_energy.shape[0]
            and np.isfinite(reverse_energy[reaction_index])
        )
        if forward_free and reverse_free:
            message = (
                f"thermodynamic consistency violation: slots free the forward and "
                f"reverse kinetics of reversible reaction {label!r} (index "
                f"{reaction_index}) independently. Independently estimated forward/"
                "reverse barriers or prefactors violate local detailed balance and "
                "the Wegscheider loop conditions. Estimate the state-function slots "
                "('adsorbate_free_energy[i]' and 'ts_intrinsic_latent[j]', with the "
                "reverse closed by detailed balance) instead, or pass "
                "allow_inconsistent_kinetics=True to acknowledge the inconsistency."
            )
            if allow_inconsistent_kinetics:
                warnings.warn(
                    "allow_inconsistent_kinetics=True: " + message,
                    UserWarning,
                    stacklevel=3,
                )
            else:
                raise ThermodynamicConsistencyError(message)
        elif explicit_reverse and (forward_free or reverse_free or latent_free):
            warnings.warn(
                f"kinetic slots on reversible reaction {label!r} (index "
                f"{reaction_index}) shift k_f while the explicitly configured "
                "reverse barrier stays fixed, so k_f / k_r no longer equals "
                "exp(-dG/kT) (detailed balance). Leave reverse_barrier_ev unset "
                "(detailed-balance closure) or use the state-function slots "
                "('adsorbate_free_energy[i]' / 'ts_intrinsic_latent[j]').",
                UserWarning,
                stacklevel=3,
            )


def _reference_vector_for_slots(
    base_parameters: ThermoKineticParameters | None,
    slots: tuple[_ResolvedSlot, ...],
) -> np.ndarray:
    values = []
    for slot in slots:
        array = getattr(base_parameters, slot.field, None)
        if array is None:
            array = jnp.zeros(slot.array_shape, dtype=float)
        values.append(
            float(jnp.ravel(jnp.asarray(array, dtype=float))[slot.write_indices[0]])
        )
    return np.asarray(values, dtype=float)


def _slot_names_for_slots(slots: tuple[_ResolvedSlot, ...]) -> tuple[str, ...]:
    return tuple(slot.name for slot in slots)


def _slot_cotangent(
    cotangent: ThermoKineticParameters,
    slots: tuple[_ResolvedSlot, ...],
) -> jax.Array:
    """Reduce a parameter-pytree cotangent vector to the slot vector."""
    entries = []
    for slot in slots:
        flat = jnp.ravel(jnp.asarray(getattr(cotangent, slot.field), dtype=float))
        entries.append(
            jnp.sum(flat[jnp.asarray(slot.cotangent_indices, dtype=jnp.int32)])
        )
    return jnp.asarray(entries, dtype=float)


def _protocol_aware_parameters(
    model: MicrokineticModel,
    protocol: ExperimentProtocol,
    params: ThermoKineticParameters,
) -> ThermoKineticParameters:
    """Re-apply electrochemical potential shifts onto slot-resolved parameters.

    For an :class:`~hetkin.electrochem.model.ElectrochemicalMicrokineticModel`
    whose protocol carries ``potential_v``, the CHE/Butler-Volmer/Marcus shifts
    are re-applied on top of the slot overrides via the public
    ``ElectrochemicalMicrokineticModel.parameters_at_potential_ph`` API (which
    also accepts explicit base parameters), so two protocols differing only in
    potential produce different predictions, Jacobians, and Fisher information.
    """

    potential = protocol.potential_v
    if potential is None:
        return params
    from hetkin.electrochem.model import ElectrochemicalMicrokineticModel

    if not isinstance(model, ElectrochemicalMicrokineticModel):
        return params
    return model.parameters_at_potential_ph(
        potential=float(potential),
        pH=float(getattr(model, "pH", 0.0) or 0.0),
        temperature=protocol.temperature_k,
        base_parameters=params,
    )


def _build_parameters_for_slots(
    base_parameters: ThermoKineticParameters | None,
    slots: tuple[_ResolvedSlot, ...],
    vector: jax.Array,
) -> ThermoKineticParameters:
    from dataclasses import replace

    if base_parameters is None:
        raise ValueError("base_parameters must be initialized before build_parameters")
    # Group slot writes by target field so assembly does one scatter per
    # distinct field (O(fields) instead of O(N) eager array copies).
    grouped: dict[str, tuple[tuple[int, ...], list[int], list[int]]] = {}
    for pos, slot in enumerate(slots):
        entry = grouped.get(slot.field)
        if entry is None:
            entry = (slot.array_shape, [], [])
            grouped[slot.field] = entry
        _, write_idx, vec_pos = entry
        # Deduplicate write indices within a slot (e.g. diagonal symmetric
        # interaction entries) so scatter-update VJP counts each entry once.
        for idx in dict.fromkeys(slot.write_indices):
            write_idx.append(int(idx))
            vec_pos.append(pos)
    vec = jnp.asarray(vector, dtype=float)
    updates: dict[str, jax.Array] = {}
    for field_name, (array_shape, write_idx, vec_pos) in grouped.items():
        array = getattr(base_parameters, field_name, None)
        if array is None:
            array = jnp.zeros(array_shape, dtype=float)
        array = jnp.asarray(array, dtype=float)
        idx_arr = jnp.asarray(write_idx, dtype=jnp.int32)
        val_arr = vec[jnp.asarray(vec_pos, dtype=jnp.int32)]
        updates[field_name] = (
            jnp.ravel(array).at[idx_arr].set(val_arr).reshape(array.shape)
        )
    return replace(base_parameters, **updates)  # type: ignore[arg-type]


def _noise_vector_for_names(
    noise_std: float | Mapping[str, float],
    names: Sequence[str],
) -> jax.Array:
    if isinstance(noise_std, Mapping):
        return jnp.asarray([float(noise_std[name]) for name in names], dtype=float)
    return jnp.full((len(names),), float(noise_std), dtype=float)


# Mapping from likelihood kind to the noise-scale configuration key it expects.
_LIKELIHOOD_SCALE_KEYS: Mapping[str, str] = {
    "gaussian": "standard_deviation",
    "normal": "standard_deviation",
    "relative_gaussian": "relative_standard_deviation",
    "relative": "relative_standard_deviation",
    "student_t": "scale",
    "student-t": "scale",
    "studentt": "scale",
    "lognormal": "standard_deviation",
}


def _normalize_likelihood_spec(
    likelihood: str | Mapping[str, object] | object | None,
    noise_vector: jax.Array,
) -> str | Mapping[str, object] | object | None:
    """Resolve the ``likelihood`` argument into the dispatcher's configuration.

    ``None`` keeps the built-in diagonal Gaussian. Strings and mappings are
    normalized to a ``{"kind": ..., ...}`` mapping; when a scale-aware kind is
    given without an explicit scale, the per-observable ``noise_std`` vector is
    injected so that e.g. ``likelihood="gaussian"`` reproduces the default
    behaviour. Schema-like objects are forwarded untouched.
    """

    if likelihood is None:
        return None
    if isinstance(likelihood, str):
        spec: dict[str, object] = {"kind": likelihood}
    elif isinstance(likelihood, Mapping):
        spec = dict(likelihood)
    else:
        return likelihood
    kind = str(spec.get("kind", "gaussian")).lower()
    scale_key = _LIKELIHOOD_SCALE_KEYS.get(kind)
    if scale_key is not None and not (
        {"standard_deviation", "relative_standard_deviation", "scale"} & spec.keys()
    ):
        spec[scale_key] = noise_vector
    return spec


def _likelihood_kind(spec: str | Mapping[str, object] | object) -> str:
    if isinstance(spec, str):
        return spec.lower()
    if isinstance(spec, Mapping):
        return str(spec.get("kind", "gaussian")).lower()
    return str(getattr(spec, "kind", "gaussian")).lower().split(".")[-1]


@dataclass(frozen=True)
class GaussianPrior:
    """Diagonal Gaussian prior over inferred parameter slots."""

    mean: float | Mapping[str, float] | Sequence[float | None] | None = None
    std: float | Mapping[str, float] | Sequence[float | None] = 1.0


def _resolve_gaussian_priors(
    slot_names: tuple[str, ...],
    reference: np.ndarray,
    *,
    prior: GaussianPrior | Mapping[str, tuple[float, float]] | None,
    prior_mean: float | Mapping[str, float] | Sequence[float | None] | None,
    prior_std: float | Mapping[str, float] | Sequence[float | None] | None,
) -> tuple[tuple[float | None, ...], tuple[float | None, ...]]:
    n = len(slot_names)
    means: list[float | None] = [None] * n
    stds: list[float | None] = [None] * n
    if isinstance(prior, GaussianPrior):
        prior_mean = prior.mean if prior_mean is None else prior_mean
        prior_std = prior.std if prior_std is None else prior_std
    elif isinstance(prior, Mapping):
        for idx, slot in enumerate(slot_names):
            if slot in prior:
                pair = prior[slot]
                means[idx] = float(pair[0])
                stds[idx] = float(pair[1])
    if prior_std is not None:
        if isinstance(prior_std, (int, float, np.number)):
            for idx in range(n):
                stds[idx] = float(prior_std)
        elif isinstance(prior_std, Mapping):
            for idx, slot in enumerate(slot_names):
                if slot in prior_std and prior_std[slot] is not None:
                    stds[idx] = float(prior_std[slot])
        else:
            if len(prior_std) != n:
                raise ValueError(
                    f"prior_std length {len(prior_std)} does not match {n} slots"
                )
            for idx, val in enumerate(prior_std):
                if val is not None:
                    stds[idx] = float(val)
    if prior_mean is not None:
        if isinstance(prior_mean, (int, float, np.number)):
            for idx in range(n):
                means[idx] = float(prior_mean)
        elif isinstance(prior_mean, Mapping):
            for idx, slot in enumerate(slot_names):
                if slot in prior_mean and prior_mean[slot] is not None:
                    means[idx] = float(prior_mean[slot])
        else:
            if len(prior_mean) != n:
                raise ValueError(
                    f"prior_mean length {len(prior_mean)} does not match {n} slots"
                )
            for idx, val in enumerate(prior_mean):
                if val is not None:
                    means[idx] = float(val)
    for idx in range(n):
        if stds[idx] is not None:
            if float(stds[idx]) <= 0.0:  # type: ignore[arg-type]
                raise ValueError(f"prior_std for {slot_names[idx]!r} must be positive")
            if means[idx] is None:
                means[idx] = float(reference[idx])
    return tuple(means), tuple(stds)


@dataclass(frozen=True)
class MAPResult:
    """Maximum-a-posteriori estimate."""

    parameters: dict[str, float]
    log_likelihood: float
    converged: bool
    n_iterations: int
    message: str
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PosteriorResult:
    """Laplace (Gaussian) posterior approximation around the MAP."""

    map: MAPResult
    covariance: dict[str, dict[str, float]]
    marginal_std: dict[str, float]
    correlation: dict[str, dict[str, float]]
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass
class InferenceProblem:
    """Fit model parameters to observed data under an explicit protocol.

    Parameters
    ----------
    model:
        A compiled mean-field :class:`~hetkin.meanfield.model.MicrokineticModel`.
    protocol:
        The experimental conditions.
    observation:
        The explicit observation operator.
    data:
        Observed values, keyed by observable name.
    noise_std:
        Observation noise standard deviation(s). A single float applies to every
        observable; a mapping keys by observable name.
    parameter_slots:
        Which parameters to estimate. Supported namespaces:

        * kinetic fields, e.g. ``("prefactor_log[0]", "base_activation_energy[0]")``
          (legacy, kept for unit tests and backward compatibility);
        * the thermodynamically consistent state-function slots
          ``"adsorbate_free_energy[i]"`` (maps to ``species_energies[i]``,
          adsorbate species only) and ``"ts_intrinsic_latent[j]"`` (maps to
          ``intrinsic_barrier_latent[j]``; the reverse direction is closed by
          detailed balance);
        * ``"symmetric_interaction[m]"``: the m-th entry (row-major, diagonal
          included) of the upper triangle of the symmetric coverage-interaction
          matrix, written to both ``[i, k]`` and ``[k, i]``.

        Declaring one-sided kinetic slots (a forward field together with
        ``reverse_prefactor_log`` / ``reverse_activation_energy``) for the same
        reversible reaction raises :class:`ThermodynamicConsistencyError`; pass
        ``allow_inconsistent_kinetics=True`` to acknowledge it.
    base_parameters:
        Reference :class:`ThermoKineticParameters`; defaults to
        ``model.build_runtime_parameters(protocol.temperature_k)``.
    allow_inconsistent_kinetics:
        Explicitly allow one-sided kinetic slots on reversible reactions (the
        thermodynamic-consistency error becomes a warning). Default ``False``.
    likelihood:
        Optional likelihood specification forwarded to
        :func:`hetkin.observations.likelihoods.log_likelihood`: a kind string
        (``"gaussian"``, ``"relative_gaussian"``, ``"student_t"``,
        ``"lognormal"``, ``"poisson"``, ``"calibrated"``, ``"none"``), a mapping
        such as ``{"kind": "student_t", "scale": 0.2}``, or a schema-like noise
        object. Scale-aware kinds without an explicit scale fall back to
        ``noise_std``. ``None`` (the default) reproduces the built-in diagonal
        Gaussian exactly.
    """

    model: MicrokineticModel
    protocol: ExperimentProtocol
    observation: ChannelObservationModel
    data: Mapping[str, float]
    noise_std: float | Mapping[str, float] = 1.0
    parameter_slots: tuple[str, ...] = ()
    base_parameters: ThermoKineticParameters | None = None
    allow_inconsistent_kinetics: bool = False
    prior: GaussianPrior | Mapping[str, tuple[float, float]] | None = None
    prior_mean: float | Mapping[str, float] | Sequence[float | None] | None = None
    prior_std: float | Mapping[str, float] | Sequence[float | None] | None = None
    likelihood: str | Mapping[str, object] | object | None = None
    steady_state_tolerance: float = 1.0e-10

    _slots: tuple[_ResolvedSlot, ...] = field(default=(), init=False)
    _prior_means: tuple[float | None, ...] = field(default=(), init=False)
    _prior_stds: tuple[float | None, ...] = field(default=(), init=False)
    _likelihood_spec: str | Mapping[str, object] | object | None = field(
        default=None, init=False, repr=False
    )
    _compiled_kernels: tuple[tuple[object, ...], Any, Any] | None = field(
        default=None, init=False, repr=False
    )
    _compiled_log_ratio_kernels: tuple[tuple[object, ...], Any, Any] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.base_parameters is None:
            self.base_parameters = self.model.build_runtime_parameters(
                temperature=self.protocol.temperature_k
            )
        self._slots = _parse_and_validate_slots(
            self.parameter_slots,
            self.base_parameters,
            network=self.model.network,
            allow_inconsistent_kinetics=self.allow_inconsistent_kinetics,
            owner_name="InferenceProblem",
        )
        missing = [name for name in self.observation.names() if name not in self.data]
        if missing:
            raise KeyError(f"data is missing observables: {missing}")
        if self.likelihood is not None:
            self._likelihood_spec = _normalize_likelihood_spec(
                self.likelihood, self._noise_vector()
            )
        if (
            self.prior is not None
            or self.prior_mean is not None
            or self.prior_std is not None
        ):
            self._prior_means, self._prior_stds = _resolve_gaussian_priors(
                self.slot_names(),
                self.reference_vector(),
                prior=self.prior,
                prior_mean=self.prior_mean,
                prior_std=self.prior_std,
            )
        else:
            n_slots = len(self._slots)
            self._prior_means = (None,) * n_slots
            self._prior_stds = (None,) * n_slots

    @property
    def has_prior(self) -> bool:
        """Whether at least one slot has a Gaussian prior configured."""
        return any(std is not None for std in self._prior_stds)

    # ------------------------------------------------------------------
    # Parameter vector <-> ThermoKineticParameters
    # ------------------------------------------------------------------

    def reference_vector(self) -> np.ndarray:
        """The reference parameter values (the base parameters at the slots)."""
        return _reference_vector_for_slots(self.base_parameters, self._slots)

    def slot_names(self) -> tuple[str, ...]:
        return _slot_names_for_slots(self._slots)

    def build_parameters(self, vector: jax.Array) -> ThermoKineticParameters:
        """Build a :class:`ThermoKineticParameters` with the slots overridden."""
        return _build_parameters_for_slots(self.base_parameters, self._slots, vector)

    # ------------------------------------------------------------------
    # Forward model + likelihood
    # ------------------------------------------------------------------

    def _noise_vector(self) -> jax.Array:
        return _noise_vector_for_names(self.noise_std, self.observation.names())

    def _observed_vector(self) -> jax.Array:
        return jnp.asarray(
            [float(self.data[name]) for name in self.observation.names()], dtype=float
        )

    def _gas_pressures(self) -> jax.Array:
        from hetkin.analysis.sensitivity import _resolve_gas_pressures

        return _resolve_gas_pressures(self.model, self.protocol.gas_partial_pressures)

    def _protocol_parameters(self, vector: jax.Array) -> ThermoKineticParameters:
        """Slot-resolved runtime parameters, evaluated at the protocol potential."""
        return _protocol_aware_parameters(
            self.model, self.protocol, self.build_parameters(vector)
        )

    def _observe(
        self,
        theta: jax.Array,
        params: ThermoKineticParameters,
        *,
        theta_vacant: jax.Array | None = None,
    ) -> jax.Array:
        """Evaluate ``H_k(theta, params)`` at a fixed coverage state."""
        rates = self.model.net_rates_array(
            theta,
            parameters=params,
            temperature=self.protocol.temperature_k,
            gas_partial_pressures=self._gas_pressures(),
            theta_vacant=theta_vacant,
        )
        return self.observation.predict(
            net_rates=rates,
            reaction_labels=tuple(self.model.network.reaction_labels),
            coverages=theta,
            adsorbate_names=tuple(
                self.model.network.species_names[idx]
                for idx in self.model.adsorbate_indices
            ),
        )

    def _solve_steady_state(self, vector: jax.Array) -> jax.Array:
        """One concrete steady-state solve at the given parameter vector."""
        return self.model.solve_steady_state_coverages(
            parameters=self._protocol_parameters(vector),
            temperature=self.protocol.temperature_k,
            gas_partial_pressures=self._gas_pressures(),
            tolerance=self.steady_state_tolerance,
        )

    def _solve_steady_state_root(
        self, vector: jax.Array
    ) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
        """Solve steady state and preserve analytic vacancy and log-ratio coordinates."""
        if hasattr(self.model, "solve_steady_state_coverages_with_status"):
            theta, status = self.model.solve_steady_state_coverages_with_status(
                parameters=self._protocol_parameters(vector),
                temperature=self.protocol.temperature_k,
                gas_partial_pressures=self._gas_pressures(),
                tolerance=self.steady_state_tolerance,
            )
            return (
                theta,
                getattr(status, "vacant_coverages", None),
                getattr(status, "log_ratios", None),
                getattr(status, "active_mask", None),
            )
        return self._solve_steady_state(vector), None, None, None

    def predict_observables(self, vector: jax.Array) -> jax.Array:
        """Evaluate ``H_k(theta, params)`` for the given parameter vector."""
        v = jnp.asarray(vector, dtype=float)
        theta, vac, _, _ = self._solve_steady_state_root(v)
        return self._observe(theta, self._protocol_parameters(v), theta_vacant=vac)

    def _log_likelihood_from_prediction(self, predicted: jax.Array) -> jax.Array:
        """Log-likelihood of the data for a vector of predicted observables."""
        observed = self._observed_vector()
        if self._likelihood_spec is None:
            noise = self._noise_vector()
            residual = predicted - observed
            return -0.5 * jnp.sum(residual**2 / noise**2) - 0.5 * jnp.sum(
                jnp.log(2.0 * jnp.pi * noise**2)
            )
        return _likelihoods.log_likelihood(observed, predicted, self._likelihood_spec)

    def log_likelihood(self, vector: jax.Array) -> jax.Array:
        """Log-likelihood of the data given the parameter vector."""
        return self._log_likelihood_from_prediction(self.predict_observables(vector))

    def negative_log_likelihood(self, vector: np.ndarray) -> float:
        return float(-self.log_likelihood(jnp.asarray(vector, dtype=float)))

    def log_prior(self, vector: jax.Array) -> jax.Array:
        """Diagonal Gaussian log-prior over slots (0.0 when no prior is set)."""
        total = jnp.asarray(0.0, dtype=float)
        for idx, (mean, std) in enumerate(
            zip(self._prior_means, self._prior_stds, strict=True)
        ):
            if mean is not None and std is not None and std > 0.0:
                z = (vector[idx] - float(mean)) / float(std)
                total = total - 0.5 * (z * z + jnp.log(2.0 * jnp.pi * float(std) ** 2))
        return total

    def log_posterior(self, vector: jax.Array) -> jax.Array:
        """Unnormalized log-posterior ``log_likelihood(vector) + log_prior(vector)``."""
        return self.log_likelihood(vector) + self.log_prior(vector)

    def negative_log_posterior(self, vector: np.ndarray) -> float:
        arr = jnp.asarray(vector, dtype=float)
        return float(-(self.log_likelihood(arr) + self.log_prior(arr)))

    def _prior_gradient(self, vector: np.ndarray) -> np.ndarray:
        grad = np.zeros(len(self._slots), dtype=float)
        for idx, (mean, std) in enumerate(
            zip(self._prior_means, self._prior_stds, strict=True)
        ):
            if mean is not None and std is not None and std > 0.0:
                grad[idx] = -(float(vector[idx]) - float(mean)) / (float(std) ** 2)
        return grad

    def _prior_precision(self) -> np.ndarray:
        prec = np.zeros((len(self._slots), len(self._slots)), dtype=float)
        for idx, std in enumerate(self._prior_stds):
            if std is not None and std > 0.0:
                prec[idx, idx] = 1.0 / (float(std) ** 2)
        return prec

    def log_posterior_gradient(self, vector: np.ndarray) -> np.ndarray:
        """Gradient of ``log_likelihood + log_prior``."""
        return cast(
            np.ndarray,
            self.log_likelihood_gradient(vector) + self._prior_gradient(vector),
        )

    def _jacobian_from_state(self, vector: jax.Array, theta_ss: jax.Array) -> jax.Array:
        """IFT Jacobian ``d y_pred / d param`` given a concrete steady state.

        The steady-state coverage is assumed solved at the current parameters;
        ``d theta / d param = -J^{-1} dF/dparam`` is evaluated in closed form
        (``F`` the surface source terms, ``J`` its coverage Jacobian) and
        chained through the observation operator. This is the
        implicit-function-theorem differentiable steady state: the gradient is
        exact and immune to Newton stalls of a traced solver (which is why we do
        *not* differentiate through the ``lax.while_loop`` Newton iteration).
        The linear solve uses :func:`hetkin.core.linear_solve.solve_ift_linear`,
        which applies a diagonal Jacobian shift only when the Jacobian is singular
        -- an unconditional regularizer would limit stiff-mechanism gradients to
        roughly ``1e-5`` relative accuracy.
        """
        params = self._protocol_parameters(vector)
        n_params = vector.shape[0]
        if self.model.n_adsorbates == 0:
            d_theta_d_param = jnp.zeros((0, n_params), dtype=float)
        else:

            def residual_at_theta(theta: jax.Array) -> jax.Array:
                return self.model.surface_source_terms(
                    theta,
                    parameters=params,
                    temperature=self.protocol.temperature_k,
                    gas_partial_pressures=self._gas_pressures(),
                )

            def residual_at_param(v: jax.Array) -> jax.Array:
                return self.model.surface_source_terms(
                    theta_ss,
                    parameters=self._protocol_parameters(v),
                    temperature=self.protocol.temperature_k,
                    gas_partial_pressures=self._gas_pressures(),
                )

            jacobian = jax.jacfwd(residual_at_theta)(theta_ss)
            d_f_d_param = jax.jacfwd(residual_at_param)(vector)
            d_theta_d_param = -solve_ift_linear(jacobian, d_f_d_param)

        d_y_d_theta = jax.jacfwd(lambda th: self._observe(th, params))(theta_ss)
        d_y_d_param_direct = jax.jacfwd(
            lambda v: self._observe(theta_ss, self._protocol_parameters(v))
        )(vector)
        return cast(jax.Array, d_y_d_theta @ d_theta_d_param + d_y_d_param_direct)

    def _gradient_from_state(self, vector: jax.Array, theta_ss: jax.Array) -> jax.Array:
        """IFT-adjoint log-likelihood gradient given a concrete steady state.

        With ``g = dL/d y_pred`` (one reverse pass through the likelihood only),
        ``D_theta = dL/d theta|_p`` and ``D_p = dL/d p|_theta`` from a single
        VJP of the observation operator, the transposed implicit system
        ``J^T lambda = D_theta`` is solved with
        :func:`hetkin.core.linear_solve.solve_ift_linear` and the steady-state
        contribution is added as ``-vjp_F(lambda)`` (a single VJP of the
        residual w.r.t. the parameters). Both VJPs are reverse-mode, so the
        cost per gradient is independent of the number of estimated parameters
        apart from the linear algebra on the parameter object.
        """
        params = self._protocol_parameters(vector)
        predicted = self._observe(theta_ss, params)
        d_log_d_pred = jax.grad(self._log_likelihood_from_prediction)(predicted)
        # Differentiate directly through ``self._protocol_parameters(v)`` (just
        # as ``_jacobian_from_state`` does) so electrochemical potential/pH
        # transformations and coupled slot mappings propagate exact cotangents.
        d_theta, d_params = jax.vjp(
            lambda theta, v: self._observe(theta, self._protocol_parameters(v)),
            theta_ss,
            vector,
        )[1](d_log_d_pred)
        if self.model.n_adsorbates == 0:
            return cast(jax.Array, d_params)

        def residual(theta: jax.Array, p: ThermoKineticParameters) -> jax.Array:
            return self.model.surface_source_terms(
                theta,
                parameters=p,
                temperature=self.protocol.temperature_k,
                gas_partial_pressures=self._gas_pressures(),
            )

        jacobian_theta = jax.jacfwd(lambda th: residual(th, params))(theta_ss)
        # lambda solves J^T lambda = dL/dtheta; the explicit transpose keeps
        # solve_ift_linear untouched (its probe then tests J^T, whose singular
        # values equal those of J).
        lam = solve_ift_linear(jacobian_theta.T, d_theta)
        (steady_state_correction,) = jax.vjp(
            lambda v: residual(theta_ss, self._protocol_parameters(v)),
            vector,
        )[1](lam)
        return cast(jax.Array, d_params - steady_state_correction)

    def _log_ratio_operators(
        self,
    ) -> tuple[
        float,
        Callable[..., tuple[jax.Array, jax.Array]],
        Callable[..., tuple[jax.Array, jax.Array]],
        jax.Array,
        int,
        bool,
        Callable[[jax.Array, jax.Array, jax.Array, Any, jax.Array], jax.Array],
    ]:
        from hetkin.meanfield._log_ratio_solver import (
            _Z_CLIP,
            equilibrated_linear_solve,
            residual_z_of_core,
            z_to_coverages,
        )
        from hetkin.meanfield._steady_solvers import (
            _log_ratio_rate_terms_fn,
            _log_ratio_site_groups,
        )

        group_ids, n_groups = _log_ratio_site_groups(self.model)
        group_ids_jnp = jnp.asarray(group_ids)
        closed = bool(getattr(self.model, "_closed_site_conservation", False))
        rate_terms = _log_ratio_rate_terms_fn(self.model)
        residual_z = residual_z_of_core(
            rate_terms, group_ids_jnp, n_groups, closed=closed
        )
        return (
            _Z_CLIP,
            equilibrated_linear_solve,
            z_to_coverages,
            group_ids_jnp,
            n_groups,
            closed,
            residual_z,
        )

    def _jacobian_from_log_ratio(
        self, vector: jax.Array, z_ss: jax.Array, active_mask: jax.Array
    ) -> jax.Array:
        """IFT observable Jacobian in log-ratio coordinates with analytic vacancy."""
        (
            z_clip,
            equilibrated_linear_solve,
            z_to_coverages,
            group_ids_jnp,
            n_groups,
            closed,
            residual_z,
        ) = self._log_ratio_operators()
        active = jnp.asarray(active_mask, dtype=bool)
        active_diff = active & (jnp.abs(z_ss) < z_clip)
        temp_jnp = jnp.asarray(self.protocol.temperature_k, dtype=float)
        gpp_jnp = self._gas_pressures()

        def _observe_z(zv: jax.Array, v: jax.Array) -> jax.Array:
            th_v, tv_v = z_to_coverages(
                zv, active, group_ids_jnp, n_groups, closed=closed
            )
            return self._observe(th_v, self._protocol_parameters(v), theta_vacant=tv_v)

        def _res_z(zv: jax.Array, v: jax.Array) -> jax.Array:
            rp_v = self.model._resolve_kinetic_parameters(
                self._protocol_parameters(v), self.protocol.temperature_k
            )
            return residual_z(zv, temp_jnp, gpp_jnp, rp_v, active)

        jac_z = jax.jacfwd(lambda zv: _res_z(zv, vector))(z_ss)
        jac_v = jax.jacfwd(lambda v: _res_z(z_ss, v))(vector)
        dz_dv, _ = equilibrated_linear_solve(jac_z, -jac_v, active_diff)
        dy_dz = jax.jacfwd(lambda zv: _observe_z(zv, vector))(z_ss)
        dy_dv = jax.jacfwd(lambda v: _observe_z(z_ss, v))(vector)
        return cast(jax.Array, dy_dz @ dz_dv + dy_dv)

    def _gradient_from_log_ratio(
        self, vector: jax.Array, z_ss: jax.Array, active_mask: jax.Array
    ) -> jax.Array:
        """IFT-adjoint log-likelihood gradient in log-ratio coordinates with analytic vacancy."""
        (
            z_clip,
            equilibrated_linear_solve,
            z_to_coverages,
            group_ids_jnp,
            n_groups,
            closed,
            residual_z,
        ) = self._log_ratio_operators()
        active = jnp.asarray(active_mask, dtype=bool)
        active_diff = active & (jnp.abs(z_ss) < z_clip)
        temp_jnp = jnp.asarray(self.protocol.temperature_k, dtype=float)
        gpp_jnp = self._gas_pressures()

        def _observe_z(zv: jax.Array, v: jax.Array) -> jax.Array:
            th_v, tv_v = z_to_coverages(
                zv, active, group_ids_jnp, n_groups, closed=closed
            )
            return self._observe(th_v, self._protocol_parameters(v), theta_vacant=tv_v)

        def _res_z(zv: jax.Array, v: jax.Array) -> jax.Array:
            rp_v = self.model._resolve_kinetic_parameters(
                self._protocol_parameters(v), self.protocol.temperature_k
            )
            return residual_z(zv, temp_jnp, gpp_jnp, rp_v, active)

        predicted = _observe_z(z_ss, vector)
        d_log_d_pred = jax.grad(self._log_likelihood_from_prediction)(predicted)
        d_z, d_params = jax.vjp(_observe_z, z_ss, vector)[1](d_log_d_pred)
        jac_z = jax.jacfwd(lambda zv: _res_z(zv, vector))(z_ss)
        lam, _ = equilibrated_linear_solve(jac_z.T, d_z, active_diff)
        (steady_state_correction,) = jax.vjp(lambda v: _res_z(z_ss, v), vector)[1](lam)
        return cast(jax.Array, d_params - steady_state_correction)

    def _kernel_cache_key(self) -> tuple[object, ...]:
        """Identity of everything the compiled kernels bake in at trace time."""
        noise_key: object = (
            tuple(
                sorted((name, float(value)) for name, value in self.noise_std.items())
            )
            if isinstance(self.noise_std, Mapping)
            else float(self.noise_std)
        )
        data_key = tuple(
            (name, float(self.data[name])) for name in self.observation.names()
        )
        return (
            tuple(self.parameter_slots),
            self.observation.names(),
            float(self.protocol.temperature_k),
            tuple(
                sorted(
                    (k, float(v))
                    for k, v in self.protocol.gas_partial_pressures.items()
                )
            ),
            (
                None
                if self.protocol.potential_v is None
                else float(self.protocol.potential_v)
            ),
            noise_key,
            data_key,
            _likelihood_kind(self._likelihood_spec) if self._likelihood_spec else None,
            float(self.steady_state_tolerance),
        )

    def _compiled_kernels_for(self) -> tuple[Any, Any]:
        """JIT-compiled (Jacobian, gradient) kernels cached per problem state.

        The steady-state solve itself runs eagerly (concrete ``theta_ss``); the
        three Jacobian forward-mode sweeps / adjoint VJPs and the linear solve
        are fully traceable given that state, so they are compiled once per
        (slots, protocol, data, noise, likelihood) key. This removes the eager
        dispatch overhead that otherwise dominates warm gradient calls by
        orders of magnitude.
        """

        key = self._kernel_cache_key()
        if self._compiled_kernels is None or self._compiled_kernels[0] != key:
            self._compiled_kernels = (
                key,
                jax.jit(self._jacobian_from_state),
                jax.jit(self._gradient_from_state),
            )
        return self._compiled_kernels[1], self._compiled_kernels[2]

    def _compiled_log_ratio_kernels_for(self) -> tuple[Any, Any]:
        """JIT-compiled log-ratio IFT (Jacobian, gradient) kernels cached per problem state."""
        key = self._kernel_cache_key()
        if (
            self._compiled_log_ratio_kernels is None
            or self._compiled_log_ratio_kernels[0] != key
        ):
            self._compiled_log_ratio_kernels = (
                key,
                jax.jit(self._jacobian_from_log_ratio),
                jax.jit(self._gradient_from_log_ratio),
            )
        return self._compiled_log_ratio_kernels[1], self._compiled_log_ratio_kernels[2]

    def _use_log_ratio_ift(
        self, z_ss: jax.Array | None, active_mask: jax.Array | None
    ) -> bool:
        return bool(
            z_ss is not None
            and active_mask is not None
            and self.model.n_adsorbates > 0
            and not getattr(self.model, "_closed_site_conservation", False)
        )

    def _predict_and_jacobian(self, vector: jax.Array) -> tuple[jax.Array, jax.Array]:
        """One steady-state solve; returns ``(prediction, IFT Jacobian)``."""
        v = jnp.asarray(vector, dtype=float)
        theta_ss, vac, z_ss, active_mask = self._solve_steady_state_root(v)
        prediction = self._observe(
            theta_ss, self._protocol_parameters(v), theta_vacant=vac
        )
        if self._use_log_ratio_ift(z_ss, active_mask):
            kernel, _ = self._compiled_log_ratio_kernels_for()
            return prediction, cast(jax.Array, kernel(v, z_ss, active_mask))
        kernel, _ = self._compiled_kernels_for()
        return prediction, cast(jax.Array, kernel(v, theta_ss))

    def _ift_observable_jacobian(self, vector: jax.Array) -> jax.Array:
        """IFT Jacobian ``d y_pred / d param`` with a concrete steady-state solve."""
        v = jnp.asarray(vector, dtype=float)
        theta_ss, _vac, z_ss, active_mask = self._solve_steady_state_root(v)
        if self._use_log_ratio_ift(z_ss, active_mask):
            kernel, _ = self._compiled_log_ratio_kernels_for()
            return cast(jax.Array, kernel(v, z_ss, active_mask))
        kernel, _ = self._compiled_kernels_for()
        return cast(jax.Array, kernel(v, theta_ss))

    def log_likelihood_gradient(self, vector: np.ndarray) -> np.ndarray:
        """Exact gradient of the log-likelihood via the IFT-adjoint steady state.

        One eager steady-state solve per call; the adjoint evaluation runs in a
        cached ``jax.jit``-compiled kernel, so warm calls are not dominated by
        eager dispatch and the cost does not scale with the number of estimated
        parameters through a full forward-mode Jacobian.
        """
        v = jnp.asarray(vector, dtype=float)
        theta_ss, _vac, z_ss, active_mask = self._solve_steady_state_root(v)
        if self._use_log_ratio_ift(z_ss, active_mask):
            _, gradient_kernel = self._compiled_log_ratio_kernels_for()
            gradient = cast(jax.Array, gradient_kernel(v, z_ss, active_mask))
        else:
            _, gradient_kernel = self._compiled_kernels_for()
            gradient = cast(jax.Array, gradient_kernel(v, theta_ss))
        return np.asarray(gradient, dtype=float)

    def implicit_residual_jacobian(
        self,
        vector: np.ndarray,
        *,
        residual_fn: Any | None = None,
    ) -> np.ndarray:
        """Forward-mode IFT Jacobian of the residual vector w.r.t. the parameters.

        The default residual vector is the standardized Gaussian measurement
        residual ``(y_pred - y_obs) / sigma``; pass ``residual_fn(theta_ads,
        theta_vacant, prediction, parameters)`` to use another residual vector
        (e.g. ``arcsinh`` rate residuals).  Returns an ``(N_res, N_p)`` array,
        the natural Jacobian input of a Gauss-Newton least-squares fit.
        """
        from .residuals import implicit_residual_jacobian as _implicit_jacobian

        return _implicit_jacobian(self, vector, residual_fn=residual_fn)

    # ------------------------------------------------------------------
    # MAP + posterior
    # ------------------------------------------------------------------

    def map_estimate(
        self,
        *,
        method: str = "L-BFGS-B",
        maxiter: int = 200,
        x0: np.ndarray | None = None,
        bounds: tuple[tuple[float | None, float | None], ...] | None = None,
        starts: tuple[np.ndarray, ...] | list[np.ndarray] = (),
        n_starts: int = 1,
        start_scale: float = 1.0,
        adam_steps: int = 0,
        seed: int = 0,
        checkpoint: object | None = None,
    ) -> MAPResult:
        """Maximum-a-posteriori estimate with optional Adam warm-up and starts."""
        start = self.reference_vector() if x0 is None else np.asarray(x0, dtype=float)
        mode_tag = "map" if self.has_prior else "mle"
        use_pipeline = bool(starts or adam_steps) or method.lower() in {
            "adam-lbfgs",
            "adam_to_lbfgs",
            "gauss-newton",
        }
        if use_pipeline:
            optimized = optimize_map(
                self.negative_log_posterior,
                start,
                gradient=lambda value: -self.log_posterior_gradient(value),
                bounds=bounds,
                starts=starts,
                n_starts=n_starts,
                start_scale=start_scale,
                adam_steps=adam_steps or 100,
                maxiter=maxiter,
                method=(
                    "gauss-newton" if method.lower() == "gauss-newton" else "L-BFGS-B"
                ),
                seed=seed,
                callback=checkpoint if callable(checkpoint) else None,
            )
            names = self.slot_names()
            diag = dict(optimized.diagnostics)
            diag["prior_configured"] = self.has_prior
            diag["objective_mode"] = mode_tag
            diag["log_prior"] = float(
                self.log_prior(jnp.asarray(optimized.x, dtype=float))
            )
            return MAPResult(
                parameters={
                    name: float(value)
                    for name, value in zip(names, optimized.x, strict=True)
                },
                log_likelihood=float(
                    self.log_likelihood(jnp.asarray(optimized.x, dtype=float))
                ),
                converged=optimized.converged,
                n_iterations=optimized.n_iterations,
                message=optimized.message,
                diagnostics=diag,
            )

        result = minimize(
            self.negative_log_posterior,
            start,
            jac=lambda v: -self.log_posterior_gradient(v),
            bounds=bounds,
            method=method,
            options={"maxiter": maxiter},
        )
        names = self.slot_names()
        parameters = {
            name: float(value) for name, value in zip(names, result.x, strict=True)
        }
        return MAPResult(
            parameters=parameters,
            log_likelihood=float(
                self.log_likelihood(jnp.asarray(result.x, dtype=float))
            ),
            converged=bool(result.success),
            n_iterations=int(result.nit),
            message=str(result.message),
            diagnostics={
                "gradient_norm": float(
                    np.linalg.norm(self.log_posterior_gradient(result.x))
                ),
                "prior_configured": self.has_prior,
                "objective_mode": mode_tag,
                "log_prior": float(self.log_prior(jnp.asarray(result.x, dtype=float))),
            },
        )

    def gaussian_noise_vector(self) -> jax.Array:
        """The Gaussian observation noise used by the Laplace/Fisher formulas.

        For the default likelihood this is ``noise_std`` resolved per observable.
        A configured Gaussian likelihood contributes its own scale; any other
        likelihood raises, because ``J^T Sigma^{-1} J`` would be silently wrong.
        """

        spec = self._likelihood_spec
        if spec is None:
            return self._noise_vector()
        kind = _likelihood_kind(spec)
        if kind not in {"gaussian", "normal"}:
            raise ValueError(
                "the Laplace posterior and Fisher information require a Gaussian "
                f"likelihood, got kind {kind!r}"
            )
        if isinstance(spec, Mapping):
            sigma = spec.get("standard_deviation", spec.get("scale"))
            if sigma is not None and not isinstance(sigma, Mapping):
                array = jnp.asarray(sigma, dtype=float)
                if array.ndim == 0:
                    return jnp.full((len(self.observation.names()),), float(array))
                return array
        return self._noise_vector()

    def posterior(self, *, maxiter: int = 200) -> PosteriorResult:
        """Laplace (Gaussian) posterior approximation around the mode.

        For a Gaussian likelihood and Gaussian prior, precision at the mode is
        ``J^T Sigma^{-1} J + P_prior`` (``J`` the IFT Jacobian of the predicted
        observables w.r.t. the parameters). When no prior is supplied, this
        reports the scale-aware inverse Fisher information at the MLE.
        """
        map_result = self.map_estimate(maxiter=maxiter)
        map_vector = jnp.asarray(list(map_result.parameters.values()), dtype=float)
        jacobian = np.asarray(self._ift_observable_jacobian(map_vector), dtype=float)
        noise = np.asarray(self.gaussian_noise_vector(), dtype=float)
        precision = (jacobian / noise[:, None]).T @ (
            jacobian / noise[:, None]
        ) + self._prior_precision()
        laplace = laplace_posterior(np.asarray(map_vector, dtype=float), precision)
        covariance = laplace.covariance
        marginal_std = {
            name: float(np.sqrt(max(covariance[i, i], 0.0)))
            for i, name in enumerate(self.slot_names())
        }
        names = self.slot_names()
        std_matrix = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.where(std_matrix > 0.0, covariance / std_matrix, 0.0)
        diagnostics = dict(laplace.diagnostics)
        diagnostics["prior_configured"] = self.has_prior
        diagnostics["objective_mode"] = "map" if self.has_prior else "mle"
        return PosteriorResult(
            map=map_result,
            covariance={
                names[i]: {names[j]: float(covariance[i, j]) for j in range(len(names))}
                for i in range(len(names))
            },
            marginal_std=marginal_std,
            correlation={
                names[i]: {
                    names[j]: float(correlation[i, j]) for j in range(len(names))
                }
                for i in range(len(names))
            },
            diagnostics=diagnostics,
        )

    def sample_posterior(
        self,
        *,
        sampler: str = "nuts",
        n_samples: int = 1000,
        warmup: int = 500,
        seed: int = 0,
        initial_position: np.ndarray | Sequence[float] | None = None,
        start_maxiter: int = 50,
        **sampler_kwargs: Any,
    ) -> SamplingResult:
        """Draw from the posterior with Hamiltonian Monte Carlo or NUTS.

        A thin wrapper over :func:`hetkin.inference.mcmc.sample_nuts` /
        :func:`hetkin.inference.mcmc.sample_hmc` wired to this problem's
        log-posterior and its implicit log-posterior gradient. Unless
        ``initial_position`` is supplied, the chain starts from a short MAP
        polish (``map_estimate(maxiter=start_maxiter)``).
        """

        if sampler not in {"nuts", "hmc"}:
            raise ValueError(f"sampler must be 'nuts' or 'hmc', got {sampler!r}")
        if initial_position is not None:
            start = np.asarray(initial_position, dtype=float)
        else:
            start = np.asarray(
                list(self.map_estimate(maxiter=start_maxiter).parameters.values()),
                dtype=float,
            )

        def log_prob(x: np.ndarray) -> float:
            val = float(self.log_posterior(jnp.asarray(x, dtype=float)))
            return val if np.isfinite(val) else float("-inf")

        def grad_log_prob(x: np.ndarray) -> np.ndarray:
            return np.asarray(
                self.log_posterior_gradient(np.asarray(x, dtype=float)), dtype=float
            )

        if sampler == "nuts":
            return sample_nuts(
                log_prob,
                start,
                grad_log_prob=grad_log_prob,
                n_samples=n_samples,
                warmup=warmup,
                seed=seed,
                **sampler_kwargs,
            )
        return sample_hmc(
            log_prob,
            start,
            grad_log_prob=grad_log_prob,
            n_samples=n_samples,
            warmup=warmup,
            seed=seed,
            **sampler_kwargs,
        )
