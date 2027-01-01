#!/usr/bin/env python3
"""Shared mean-field solver constants, result dataclasses, and utility helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
import os
import re

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import Reaction, ReactionEquation, ReactionTerm

logger = logging.getLogger(__name__)

# float64 tiny via numpy: jnp.finfo follows the enabled x64 flag, and under a
# float32-only runtime this constant would underflow to 0.0, turning the
# zero-pressure activity clamps below into log(0) = -inf NaN poisons.
_EPS = float(np.finfo(np.float64).tiny)
TemperatureLike = float | jax.Array
# 1048576 steps: stiff transient tutorials need up to ~1M steps to converge on
# the GPU backend (CPU converges within 65536); the cap only bounds runaway
# solves, it does not slow down converged ones.
_DIFFRAX_MAX_STEPS = int(os.environ.get("HETKIN_MEANFIELD_DIFFRAX_MAX_STEPS", "1048576"))
_DIFFRAX_RTOL = float(os.environ.get("HETKIN_MEANFIELD_DIFFRAX_RTOL", "1.0e-6"))
_DIFFRAX_ATOL = float(os.environ.get("HETKIN_MEANFIELD_DIFFRAX_ATOL", "1.0e-8"))


def _diffrax_solver_name() -> str:
    """Return the requested Diffrax solver, read lazily so tests can override it.

    Read at build time (not import time) so module-level environment overrides
    in test files take effect regardless of import order.
    """
    return os.environ.get("HETKIN_MEANFIELD_DIFFRAX_SOLVER", "kvaerno5").strip().lower()


#: ``solver_method`` values that select the CatMAP-style numbers parameterisation.
#: The numbers space guarantees strictly positive, site-conserved coverages, so it
#: is the right tool when the steady state involves exactly-zero (or sub-normal)
#: coverages at which the theta-space Newton system becomes ill-conditioned.
_NUMBERS_SOLVER_METHODS: frozenset[str] = frozenset({"numbers_squared", "numbers_exponential"})

#: Moore-Penrose pseudo-inverse cutoff: singular values below ``rcond * sigma_max``
#: are truncated (least-squares minimum-norm Newton step, as in CatMAP's
#: ``NewtonRootNumbers.moore_penrose_inverse``).
_NUMBERS_DEFAULT_RCOND = 1.0e-12

#: Cap on the numbers ``x`` magnitude.  The numbers parameterisation keeps
#: coverages inside the simplex via ``theta_free = 1/(1 + sum x^2)`` (squared)
#: or ``1/(1 + sum e^x)`` (exponential); in float64 the ``+1`` is absorbed once
#: the sum exceeds ~1e16, collapsing the vacant-site fraction to zero and
#: freezing every surface reaction that requires an empty site (a spurious
#: all-occupied fixed point).  Capping ``x`` keeps ``theta_free`` representable
#: (~1e-12) so the solver can reach genuine solutions with tiny but nonzero
#: vacancy (e.g. CO-poisoned regimes where ``theta_free ~ 1e-11``).
_NUMBERS_X_NORM_CAP = 1.0e6
_NUMBERS_EXP_X_CAP = 28.0

#: Floor applied to coverages when inverting the numbers map for an initial guess.
#: Keeps ``x`` finite for squared (sqrt) and exponential (log) parameterisations.
_NUMBERS_INITIAL_THETA_FLOOR = 1.0e-300

#: ``pressure_mode`` values for the isobaric/isochoric switch.
_PRESSURE_MODES: frozenset[str] = frozenset({"isobaric", "isochoric"})

#: Final times (s) tried by the ODE fallback after Newton stalls; each
#: integration is bounded by the transient step cap so the total fallback
#: budget stays small relative to a full transient solve.
_ODE_FALLBACK_FINAL_TIMES: tuple[float, ...] = (1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0)
#: Wall-clock budget (seconds) for the whole ODE fallback, and the step budget of
#: each attempt. Without a bound a stiff network (rate constants spanning 1e50)
#: makes each attempt run to ``max_steps`` and the five attempts together never
#: return -- the steady-state call hangs instead of reporting non-convergence.
_ODE_FALLBACK_TIME_BUDGET_S: float = float(os.environ.get("HETKIN_ODE_FALLBACK_BUDGET_S", "30"))
_ODE_FALLBACK_MAX_STEPS: int = int(os.environ.get("HETKIN_ODE_FALLBACK_MAX_STEPS", "8192"))
#: Step budget for the pseudo-transient seed. It only has to move the iterate
#: away from a poor starting point, so a stiff network must not be allowed to
#: run the full 65536 steps here either.
_PSEUDO_TRANSIENT_MAX_STEPS: int = int(os.environ.get("HETKIN_PSEUDO_TRANSIENT_MAX_STEPS", "8192"))


def _finite_array(value: jax.Array) -> bool:
    return bool(jnp.all(jnp.isfinite(value)))


def _finite_float_or_none(value: jax.Array) -> float | None:
    parsed = float(value)
    if math.isfinite(parsed):
        return parsed
    return None


@dataclass(slots=True)
class SteadyStateSolveStatus:
    """Explicit convergence metadata for a mean-field steady-state solve.

    Returned by ``MicrokineticModel.solve_steady_state_coverages_with_status``.
    Under ``jit``/``vmap`` tracing the numeric fields hold raw traced arrays,
    so the object remains usable as a JAX pytree (registered below).
    """

    converged: bool | jax.Array
    residual_norm: float | jax.Array | None
    iterations: int | jax.Array
    method: str
    message: str = ""
    dynamically_stable: bool | jax.Array | None = None
    leading_jacobian_eigenvalue: float | jax.Array | None = None
    jacobian_condition_number: float | jax.Array | None = None
    jacobian_rank: int | jax.Array | None = None


jax.tree_util.register_dataclass(
    SteadyStateSolveStatus,
    data_fields=(
        "converged",
        "residual_norm",
        "iterations",
        "dynamically_stable",
        "leading_jacobian_eigenvalue",
        "jacobian_condition_number",
        "jacobian_rank",
    ),
    meta_fields=("method", "message"),
)


@dataclass(slots=True)
class SteadyStateConditionBatch:
    """Batched steady-state results over a grid of (temperature, pressure) conditions.

    Produced by ``MicrokineticModel.solve_steady_state_condition_batch``. Rows
    follow the input condition order; ``coverages`` columns follow the
    model's adsorbate ordering. When ``fallback_on_high_residual=True``,
    host-side failed rows are retried with neighbor continuation seeding,
    ODE relaxation, and Newton polish; ``n_failed`` counts remaining
    non-converged or non-finite rows.
    """

    coverages: jax.Array
    converged: jax.Array
    residual_norm: jax.Array
    iterations: jax.Array
    solver_method: str
    n_conditions: int
    n_failed: int = 0
    net_rates: jax.Array | None = None
    net_reaction_labels: tuple[str, ...] = ()


@dataclass(slots=True)
class TransientSolution:
    """Saved transient trajectory for the mean-field ODE.

    Array order metadata is carried with the trajectory so callers do not need
    to recover column meanings from the model object after the fact.
    """

    times: jax.Array
    adsorbate_coverages: jax.Array
    species_coverages: jax.Array
    net_rates: jax.Array
    adsorbate_species: tuple[str, ...] = ()
    species_names: tuple[str, ...] = ()
    reaction_labels: tuple[str, ...] = ()


def _token_counts(tokens: Sequence[str]) -> tuple[ReactionTerm, ...]:
    counts = Counter(tokens)
    return tuple(
        ReactionTerm(species=species, coefficient=float(count)) for species, count in counts.items()
    )


def _reaction_to_equation(reaction: Reaction) -> ReactionEquation:
    return ReactionEquation(
        label=reaction.label,
        reactants=_token_counts(reaction.reactants),
        products=_token_counts(reaction.products),
        reversible=reaction.reversible,
    )


_SITE_SUFFIX_RE = re.compile(r".+\(([A-Za-z0-9_]+)\)$")


def _site_token_from_species_name(name: str) -> str | None:
    normalized = str(name).strip()
    if not normalized:
        return None
    if normalized in {"*", "s", "*_s"}:
        # ``*``, ``s`` and ``*_s`` are interchangeable empty-site tokens used
        # by CatMAP-style imports; treat them as one site group so the
        # vacant-site coverage (1 - sum theta) is applied to all of them.
        return "*"
    matched = _SITE_SUFFIX_RE.fullmatch(normalized)
    if matched is not None:
        return matched.group(1)
    site_match = re.match(r".+_([A-Za-z0-9]+)$", normalized)
    if site_match is not None and site_match.group(1).lower() not in {"g", "gas"}:
        return site_match.group(1)
    return None


def _build_diffrax_solver() -> diffrax.AbstractSolver:
    solver_name = _diffrax_solver_name()
    if solver_name == "implicit_euler":
        return diffrax.ImplicitEuler()
    if solver_name == "kencarp4":
        return diffrax.KenCarp4()
    return diffrax.Kvaerno5()
