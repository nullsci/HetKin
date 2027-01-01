#!/usr/bin/env python3
"""Steady-state Newton, PTC, log-space, and numbers-space mean-field solvers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import logging
from typing import TYPE_CHECKING, Any, NamedTuple, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters
from hetkin.core._cache import BoundedIdentityCache
from hetkin.core.units import K_B_EV

from ._log_ratio_solver import (
    HOMOTOPY_STAGE_ITERATIONS,
    MAIN_MAX_ITERATIONS,
    LogRatioCoreOutput,
    compute_reachable_adsorbates,
    log_ratios_from_theta,
    make_differentiable_steady_state,
    make_log_ratio_core,
    residual_z_of_core,
)
from ._types import (
    _EPS,
    _NUMBERS_DEFAULT_RCOND,
    _NUMBERS_EXP_X_CAP,
    _NUMBERS_INITIAL_THETA_FLOOR,
    _NUMBERS_SOLVER_METHODS,
    _NUMBERS_X_NORM_CAP,
    _ODE_FALLBACK_FINAL_TIMES,
    _PRESSURE_MODES,
    _PSEUDO_TRANSIENT_MAX_STEPS,
    SteadyStateSolveStatus,
    TemperatureLike,
)

if TYPE_CHECKING:
    from .model import MicrokineticModel

logger = logging.getLogger(__name__)

#: ``solver_method`` values that select the log-ratio core.  ``"auto"`` (the
#: default) routes here; ``"log_ptc_newton"`` names the engine explicitly.
_LOG_RATIO_SOLVER_METHODS: frozenset[str] = frozenset({"auto", "log_ptc_newton"})

logger = logging.getLogger(__name__)

#: Machine-epsilon headroom (the ``c`` of the acceptance test) in the scaled
#: residual denominator: ``rho = max_i |F_i| / ((tolerance + c*eps_mach) * S_i
#: + floor)``.  ``c = 1.0e6`` places the acceptance threshold at ``~2.2e-10``
#: relative imbalance for standard tolerances (``tolerance >= 1e-12``), making
#: high-flux mechanisms deterministic near the float64 floor.  Explicit
#: sub-``1e-12`` polish tolerances (e.g. ``tolerance=1e-16``) disable this
#: headroom (``c = 0``) so iterative solvers push all the way to machine precision.
_RHO_EPS_HEADROOM = 1.0e6
#: Guard against dividing by zero for an equation whose gross flux is exactly
#: zero (mathematically ``|F_i| <= S_i``, so such a row also has ``F_i == 0``
#: and the floor only keeps ``0/0`` from producing a NaN).  It is far below any
#: physical flux scale, so it never relaxes the acceptance test.
_RHO_FLOOR = _EPS
#: float64 machine epsilon via numpy so the constant does not follow the
#: enabled-x64 flag (see the ``_EPS`` note in ``._types``).
_RHO_EPS_MACH = float(np.finfo(np.float64).eps)
#: Consecutive non-improving Newton iterations tolerated before the outer
#: theta-space loop declares a stall.  A single 5%-wobble step no longer ends
#: the iteration; repeated non-improvement does.
_NEWTON_STALL_PATIENCE = 3


def _rho_ceiling(tolerance: float) -> float:
    """Upper bound ``1 / (tol + C*eps_mach)`` reached when ``|F_i| / S_i = 1``."""
    tol = float(tolerance)
    headroom = _RHO_EPS_HEADROOM if tol >= 1.0e-12 else 0.0
    return 1.0 / max(tol + headroom * _RHO_EPS_MACH, _EPS)


def _is_better_state(
    cand_rho: jax.Array | float,
    best_rho: jax.Array | float,
    cand_norm: jax.Array | float,
    best_norm: jax.Array | float,
    *,
    tolerance: float,
) -> jax.Array:
    """True when ``(cand_rho, cand_norm)`` beats ``(best_rho, best_norm)``.

    Prefers strict reductions in the scale-invariant residual ``rho``.  When
    both states sit on a single-direction flux-saturation plateau
    (``rho >= 0.99 * rho_ceiling``, i.e. at least one species has
    ``|F_i| / S_i >= 0.99``), ``rho`` hits a flat rounding ceiling until
    coverages move off that wall; on the plateau, strict decreases in
    ``norm`` keep solvers descending instead of stalling prematurely.
    """
    c_rho = jnp.asarray(cand_rho, dtype=float)
    b_rho = jnp.asarray(best_rho, dtype=float)
    c_norm = jnp.asarray(cand_norm, dtype=float)
    b_norm = jnp.asarray(best_norm, dtype=float)
    ceiling = jnp.asarray(_rho_ceiling(tolerance), dtype=float)
    valid = jnp.isfinite(c_rho) & jnp.isfinite(c_norm)
    saturated = jnp.minimum(c_rho, b_rho) >= 0.99 * ceiling
    return valid & ((c_rho < b_rho) | (saturated & (c_norm < b_norm)))


def _scaled_residual_rho(
    model: MicrokineticModel,
    theta_ads: jax.Array,
    residual: jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    tolerance: float,
) -> jax.Array:
    """Scale-invariant steady-state acceptance residual ``rho`` (traced-safe).

    The one acceptance test used by every solver path.  For each surface
    equation ``i`` the gross flux ``S_i = sum_j |nu_ij| (r_fwd_j + r_rev_j)``
    (see :meth:`MicrokineticModel._gross_flux_scale_array`) sets the scale of
    the float64 rounding noise of that row, so the residual is judged
    relative to it:

        ``rho = max_i |F_i| / ((tolerance + C*eps_mach) * S_i + floor)``

    ``tolerance`` therefore bounds the *relative* imbalance of each equation
    against its own flux, which (i) constrains trace species whose every
    rate term lies below an absolute tolerance — a false root with a
    coverage off by orders of magnitude now fails the test — and (ii) is
    deterministic at the round-off floor of high-flux mechanisms where the
    absolute residual cannot drop below ``~eps_mach * S_i``.  The headroom
    ``C`` is large because a Newton step on a stiff mechanism solves an
    ill-conditioned linear system, and the cancellation in that solve leaves
    a relative residual floor well above one ulp; ``C = 1e6`` corresponds to
    certifying residuals down to a few parts in ``1e10`` on conditioned
    problems (the stiff two-species test reaches 1.6e-10).  Without it, a
    mathematically converged state would be flagged unconverged although no
    float64 iterate can do better.  Converged
    means ``rho <= 1`` with finite states and residuals; ``floor`` (float64
    tiny) only prevents ``0/0`` for an equation with exactly zero gross
    flux (such a row also has ``F_i == 0``, so it never relaxes the test).
    """

    if model.n_adsorbates == 0 or int(jnp.asarray(residual).shape[0]) == 0:
        return jnp.asarray(0.0, dtype=float)
    gross = model._gross_flux_scale_array(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    tol = float(tolerance)
    headroom = _RHO_EPS_HEADROOM if tol >= 1.0e-12 else 0.0
    denominator = (tol + headroom * _RHO_EPS_MACH) * gross + _RHO_FLOOR
    return jnp.max(jnp.abs(residual) / denominator)


def _candidate_scores(
    model: Any,
    candidate_states: jax.Array,
    candidate_residuals: jax.Array,
    *,
    parameters: ThermoKineticParameters | None,
    temperature: TemperatureLike | None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None,
    tolerance: float,
) -> jax.Array:
    """Score line-search candidates via ``rho``, falling back to norm on saturation/mocks."""

    norms = jnp.linalg.norm(candidate_residuals, axis=1)
    if hasattr(model, "_gross_flux_scale_array"):
        rhos = jax.vmap(
            lambda state, res: _scaled_residual_rho(
                model,
                state,
                res,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
                tolerance=tolerance,
            )
        )(candidate_states, candidate_residuals)
        finite = (
            jnp.isfinite(rhos)
            & jnp.isfinite(norms)
            & jnp.all(jnp.isfinite(candidate_states), axis=1)
        )
        min_rho = jnp.min(jnp.where(finite, rhos, jnp.inf))
        ceiling = jnp.asarray(_rho_ceiling(tolerance), dtype=float)
        scores = jnp.where(
            jnp.isfinite(min_rho) & (min_rho >= 0.99 * ceiling), norms, rhos
        )
    else:
        finite = jnp.isfinite(norms) & jnp.all(jnp.isfinite(candidate_states), axis=1)
        scores = norms
    return cast(jax.Array, jnp.where(finite, scores, jnp.inf))


@dataclasses.dataclass(slots=True)
class ScaledSteadyStateSolveStatus(SteadyStateSolveStatus):
    """Solve status extended with the scale-invariant residual ``rho``.

    Returned by ``solve_steady_state_coverages_with_status`` (a strict
    :class:`~hetkin.meanfield._types.SteadyStateSolveStatus` subclass, so
    every existing consumer keeps working).  ``scaled_residual`` is the
    ``rho`` of the acceptance test (``<= 1`` means converged relative to
    each equation's own gross flux); ``residual_norm`` keeps carrying the
    absolute L2 residual norm.

    The log-ratio core adds diagnostic fields (all default ``None`` so
    legacy constructors keep working):

    * ``log_ratios``: the converged log-ratio state ``z_i =
      ln(theta_i / theta_{*,g(i)})``;
    * ``vacant_coverages``: the analytic vacant-site coverage of each
      adsorbate's site family (the ``1 - sum(theta)`` reconstruction of the
      public API quantises trace vacancies to multiples of ``ulp(1)``);
    * ``active_mask``: the chemical-reachability mask (unreachable species
      are pinned to ``theta == 0`` and excluded from the acceptance max);
    * ``equilibrated_condition_number``: condition number of the
      row/column-equilibrated z-space Jacobian at the returned state;
    * ``strict_scaled_residual``: stricter per-row rounding-floor diagnostic
      ``max_i |F_i| / (64*K_i*eps_mach*S_i)`` for the manuscript tables
      (never used as a pass criterion);
    * ``n_homotopy_stages``: how many inverse-temperature homotopy stages
      the solve actually consumed (0 = main loop converged directly).
    * ``newton_step_norm``: infinity norm of the scaled undamped log-ratio
      Newton step ``J_z dz = -F`` at the returned state (the second stopping
      test when ``step_tolerance`` is not ``None``; see
      :func:`solve_steady_state_coverages_with_status`).
    """

    scaled_residual: float | jax.Array | None = None
    log_ratios: jax.Array | None = None
    vacant_coverages: jax.Array | None = None
    active_mask: jax.Array | None = None
    equilibrated_condition_number: float | jax.Array | None = None
    strict_scaled_residual: float | jax.Array | None = None
    n_homotopy_stages: int | jax.Array | None = None
    newton_step_norm: float | jax.Array | None = None


jax.tree_util.register_dataclass(
    ScaledSteadyStateSolveStatus,
    data_fields=(
        "converged",
        "residual_norm",
        "iterations",
        "dynamically_stable",
        "leading_jacobian_eigenvalue",
        "jacobian_condition_number",
        "jacobian_rank",
        "scaled_residual",
        "log_ratios",
        "vacant_coverages",
        "active_mask",
        "equilibrated_condition_number",
        "strict_scaled_residual",
        "n_homotopy_stages",
        "newton_step_norm",
    ),
    meta_fields=("method", "message"),
)


class _FullSolve(NamedTuple):
    """Complete solve result: the legacy 5-tuple plus log-ratio diagnostics.

    ``theta/iterations/converged/residual_norm/method`` keep the documented
    legacy semantics; the remaining fields are ``None`` for every legacy
    solver path and carry the log-ratio core's analytic-coordinate state
    otherwise.  ``scaled_residual`` is the acceptance-test ``rho``: evaluated
    on the analytic ``(theta_ads(z), theta_*(z))`` for the log-ratio core,
    and on the truncated theta state (historical behaviour) for legacy paths.
    """

    theta: jax.Array
    iterations: int | jax.Array
    converged: bool | jax.Array
    residual_norm: float | jax.Array
    method: str
    scaled_residual: float | jax.Array
    strict_scaled_residual: float | jax.Array | None = None
    vacant_coverages: jax.Array | None = None
    log_ratios: jax.Array | None = None
    active_mask: jax.Array | None = None
    equilibrated_condition_number: float | jax.Array | None = None
    n_homotopy_stages: int | jax.Array | None = None
    non_convergence_hint: str | None = None
    newton_step_norm: float | jax.Array | None = None


def _log_ratio_site_groups(model: MicrokineticModel) -> tuple[np.ndarray, int]:
    """Static adsorbate->site-family ids and family count of a model."""

    n = model.n_adsorbates
    if n == 0:
        return np.zeros((0,), dtype=np.int32), 0
    ids = np.asarray(model._adsorbate_group_ids, dtype=np.int32)
    n_groups = max(len(model._site_group_site_indices), 1)
    return ids, n_groups


def _log_ratio_rate_terms_fn(
    model: MicrokineticModel,
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, Any], tuple[jax.Array, jax.Array]
]:
    """Build the exact-vacancy ``(F, S)`` evaluator used by the log-ratio core.

    ``F`` is the surface balance and ``S`` its per-row gross flux scale; both
    come from one rate evaluation on the analytic coordinates (the vacancy
    travels through ``theta_vacant``, never through ``1 - sum(theta)``).
    """

    stoich_ads = jnp.asarray(model.network.stoichiometric_matrix)[
        jnp.asarray(model.adsorbate_indices), :
    ]

    def rate_terms(
        theta_ads: jax.Array,
        theta_vacant: jax.Array,
        temperature: jax.Array,
        gas_pressures: jax.Array,
        parameters: Any,
    ) -> tuple[jax.Array, jax.Array]:
        rates = model.net_rates_array(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
            theta_vacant=theta_vacant,
        )
        flux = stoich_ads @ rates
        gross = model._gross_flux_scale_array(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
            theta_vacant=theta_vacant,
        )
        return flux, gross

    return rate_terms


def _log_ratio_active_fn(model: MicrokineticModel) -> Callable[[jax.Array], jax.Array]:
    """Build the chemical-reachability mask evaluator of a model.

    Under closed site conservation (no vacancy site; ``sum(theta) == 1`` is
    an invariant of the network) the surface inventory itself is the source
    of every species, so the gas/vacancy-seeded propagation has no meaning
    and every adsorbate stays active.
    """

    reactant_matrix = jnp.asarray(model.network.reactant_matrix, dtype=float)
    product_matrix = jnp.asarray(model.network.product_matrix, dtype=float)
    gas_indices = np.asarray(model.network.gas_indices, dtype=int)
    adsorbate_indices = np.asarray(model.adsorbate_indices, dtype=int)
    reversible_mask = jnp.asarray(model.network.reversible_mask, dtype=float)
    n_ads = model.n_adsorbates
    closed = bool(model._closed_site_conservation)

    def active_fn(gas_pressures: jax.Array) -> jax.Array:
        if closed:
            return jnp.ones((n_ads,), dtype=bool)
        return compute_reachable_adsorbates(
            reactant_matrix=reactant_matrix,
            product_matrix=product_matrix,
            gas_available=jnp.asarray(gas_pressures, dtype=float) > 0.0,
            gas_indices=gas_indices,
            adsorbate_indices=adsorbate_indices,
            reversible_mask=reversible_mask,
            n_ads=n_ads,
        )

    return active_fn


def _structured_log_ratio_candidates(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    temperature: jax.Array,
    gas_pressures: jax.Array,
    active: jax.Array,
) -> jax.Array:
    """Four structured cold-start log-ratio candidates ``(4, n_ads)``.

    0: weak uniform coverage (``z = -1``, vacancy 20-70 %) -- keeps
    two-vacancy dissociative adsorption steps active at the start;
    1: quasi-equilibrium adsorption potential
    (``z = clip(-G_i/kT + ln p_max, -10, 10)``);
    2: high-temperature thermalised potential (``z = clip(-G_i/3kT, -8, 8)``);
    3: clean surface (``z = -6``).
    Unreachable species get ``z = 0`` (their coverage is pinned to zero by
    the mask regardless of ``z``).
    """

    n = model.n_adsorbates
    kT = K_B_EV * jnp.asarray(temperature, dtype=float)
    energies = jnp.asarray(parameters.species_energies, dtype=float)[
        jnp.asarray(model.adsorbate_indices)
    ]
    gas_arr = jnp.asarray(gas_pressures, dtype=float)
    if gas_arr.shape[0] > 0:
        p_max = jnp.max(jnp.where(gas_arr > 0.0, gas_arr, 0.0))
    else:
        p_max = jnp.asarray(1.0, dtype=float)
    log_p = jnp.log(jnp.maximum(p_max, 1.0e-6))
    z_weak = jnp.full((n,), -1.0, dtype=float)
    z_equilibrium = jnp.clip(-energies / kT + log_p, -10.0, 10.0)
    z_thermalised = jnp.clip(-energies / (3.0 * kT), -8.0, 8.0)
    z_clean = jnp.full((n,), -6.0, dtype=float)
    candidates = jnp.stack([z_weak, z_equilibrium, z_thermalised, z_clean], axis=0)
    candidates = jnp.where(
        jnp.asarray(active, dtype=bool)[None, :],
        candidates,
        jnp.zeros((1, n), dtype=float),
    )
    return candidates


def _log_ratio_candidate_set(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    temperature: TemperatureLike,
    gas_pressures: jax.Array,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    closed: bool,
    n_groups: int,
    group_ids: np.ndarray,
) -> jax.Array:
    """Structured cold starts, plus the caller's warm start as candidate 0."""

    active = _log_ratio_active_fn(model)(gas_pressures)
    candidates = _structured_log_ratio_candidates(
        model,
        parameters,
        jnp.asarray(temperature, dtype=float),
        gas_pressures,
        active,
    )
    if initial_guess is not None:
        theta_guess = model._project_adsorbates(
            model._coerce_adsorbate_coverages(initial_guess)
        )
        z_guess = log_ratios_from_theta(
            theta_guess, jnp.asarray(group_ids), n_groups, closed=closed
        )
        z_guess = jnp.where(jnp.asarray(active, dtype=bool), z_guess, 0.0)
        candidates = jnp.concatenate([z_guess[None, :], candidates], axis=0)
    return candidates


def _solve_log_ratio_steady_state_full(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "auto",
    step_tolerance: float | None = 1.0e-8,
) -> _FullSolve:
    """Solve the steady state on log-ratio coordinates (the ``auto`` engine).

    Deterministic budget: adaptive implicit-Euler PTC with an opportunistic
    Newton branch over at least 180 iterations per candidate (four structured
    cold starts race through ``jax.vmap``; a caller-supplied ``initial_guess``
    joins as a fifth candidate), followed on failure by the 3-stage
    inverse-temperature homotopy (``alpha = 0.35, 0.70, 1.0``, 80 iterations
    each).  No wall-clock ODE fallback exists on this path, so the result is
    bitwise reproducible under ``jit`` and ``vmap``.  Returns the legacy
    5-tuple fields plus the analytic-coordinate diagnostics.

    ``step_tolerance`` enables the dual stopping rule: convergence requires
    both the flux-scaled residual test (``rho <= 1``) and the infinity norm of
    the scaled undamped log-ratio Newton step to be at most
    ``step_tolerance``.  ``None`` restores the legacy flux-only stopping rule.
    """

    resolved_temperature = model.temperature if temperature is None else temperature
    resolved_params = model._resolve_kinetic_parameters(
        parameters, resolved_temperature
    )
    gas_p = model._coerce_gas_partial_pressures(gas_partial_pressures)
    n = model.n_adsorbates
    trivial_theta = jnp.zeros((n,), dtype=float)
    if n == 0:
        return _FullSolve(
            theta=trivial_theta,
            iterations=0,
            converged=True,
            residual_norm=0.0,
            method="log_ptc_newton",
            scaled_residual=0.0,
            strict_scaled_residual=0.0,
            vacant_coverages=trivial_theta,
            log_ratios=trivial_theta,
            active_mask=jnp.zeros((0,), dtype=bool),
            equilibrated_condition_number=0.0,
            n_homotopy_stages=0,
            newton_step_norm=0.0,
        )

    closed = bool(model._closed_site_conservation)
    group_ids, n_groups = _log_ratio_site_groups(model)
    rate_terms = _log_ratio_rate_terms_fn(model)
    active_fn = _log_ratio_active_fn(model)
    candidates = _log_ratio_candidate_set(
        model,
        resolved_params,
        resolved_temperature,
        gas_p,
        initial_guess=initial_guess,
        closed=closed,
        n_groups=n_groups,
        group_ids=group_ids,
    )

    core = make_log_ratio_core(
        rate_terms_fn=rate_terms,
        active_fn=active_fn,
        group_ids=jnp.asarray(group_ids),
        n_groups=n_groups,
        row_term_counts=2.0
        * jnp.sum(
            jnp.abs(
                jnp.asarray(model.network.stoichiometric_matrix)[
                    jnp.asarray(model.adsorbate_indices), :
                ]
            )
            > 0.0,
            axis=1,
        ),
        tolerance=tolerance,
        closed=closed,
        main_iterations=max(int(max_iterations), MAIN_MAX_ITERATIONS),
        stage_iterations=HOMOTOPY_STAGE_ITERATIONS,
        step_tolerance=step_tolerance,
    )

    is_traced = any(
        isinstance(leaf, jax.core.Tracer)
        for leaf in jax.tree_util.tree_leaves(
            (candidates, resolved_params, resolved_temperature, gas_p)
        )
    )

    def _run_core_with(cand: jax.Array) -> LogRatioCoreOutput:
        if is_traced:
            return core(
                cand,
                jnp.asarray(resolved_temperature, dtype=float),
                gas_p,
                resolved_params,
            )
        core_cache = getattr(model, "_log_ratio_core_jit_cache", None)
        if core_cache is None:
            core_cache = model._log_ratio_core_jit_cache = BoundedIdentityCache(
                maxsize=64
            )
        p_leaves, p_treedef = jax.tree_util.tree_flatten(resolved_params)
        cache_key = (
            p_treedef,
            int(cand.shape[0]),
            float(tolerance),
            max(int(max_iterations), MAIN_MAX_ITERATIONS),
            -1.0 if step_tolerance is None else float(step_tolerance),
        )
        jitted_core = core_cache.get(cache_key)
        if jitted_core is None:

            @jax.jit
            def _core_jitted(
                z_in: jax.Array,
                p_in: tuple[Any, ...],
                t_in: jax.Array,
                g_in: jax.Array,
            ) -> LogRatioCoreOutput:
                prms = jax.tree_util.tree_unflatten(p_treedef, p_in)
                return core(z_in, t_in, g_in, prms)

            core_cache.set(cache_key, _core_jitted, tracked_objects=(model,))
            jitted_core = _core_jitted
        return cast(
            LogRatioCoreOutput,
            jitted_core(
                cand,
                tuple(p_leaves),
                jnp.asarray(resolved_temperature, dtype=float),
                gas_p,
            ),
        )

    if initial_guess is not None and int(candidates.shape[0]) > 1:
        # Try the caller's warm guess alone first so converged warm starts
        # exit in 1-2 Newton steps instead of racing all four cold starts;
        # fall back deterministically to the cold candidates if not certified.
        if is_traced:
            warm_out = _run_core_with(candidates[:1])

            def _fallback_cold(_: None) -> LogRatioCoreOutput:
                cold_out = _run_core_with(candidates[1:])
                take_cold = cold_out.converged | (cold_out.rho < warm_out.rho)
                return cast(
                    LogRatioCoreOutput,
                    jax.tree_util.tree_map(
                        lambda c, w: jnp.where(take_cold, c, w), cold_out, warm_out
                    ),
                )

            output = jax.lax.cond(
                warm_out.converged, lambda _: warm_out, _fallback_cold, operand=None
            )
        else:
            output = _run_core_with(candidates[:1])
            if not bool(output.converged):
                cold_output = _run_core_with(candidates[1:])
                if bool(cold_output.converged) or float(cold_output.rho) < float(
                    output.rho
                ):
                    output = cold_output
    else:
        output = _run_core_with(candidates)

    theta = jnp.asarray(output.theta_ads, dtype=float)
    vacant = jnp.asarray(output.theta_vac, dtype=float)
    flux = model.surface_source_terms(
        theta,
        parameters=resolved_params,
        temperature=resolved_temperature,
        gas_partial_pressures=gas_p,
        theta_vacant=vacant,
    )
    residual_norm = jnp.linalg.norm(flux)
    n_stages = output.n_homotopy_stages
    method = "log_ptc_newton"
    hint = None
    if not is_traced:
        if int(n_stages) > 0:
            method = "log_ptc_newton_homotopy"
        if not bool(output.converged):
            hint = _log_ratio_non_convergence_hint(
                model, vacant, float(output.rho), tolerance
            )
    return _FullSolve(
        theta=theta,
        iterations=output.iterations,
        converged=output.converged,
        residual_norm=residual_norm,
        method=method,
        scaled_residual=output.rho,
        strict_scaled_residual=output.strict_rho,
        vacant_coverages=vacant,
        log_ratios=jnp.asarray(output.z, dtype=float),
        active_mask=jnp.asarray(output.active_mask, dtype=bool),
        equilibrated_condition_number=output.equilibrated_condition_number,
        n_homotopy_stages=n_stages,
        non_convergence_hint=hint,
        newton_step_norm=output.newton_step_norm,
    )


def _log_ratio_non_convergence_hint(
    model: MicrokineticModel,
    vacant: jax.Array,
    rho: float | None = None,
    tolerance: float = 1.0e-10,
) -> str | None:
    """Readable explanation when a solve ends pinned at a saturated wall.

    Fires when (a) some site family's vacancy collapsed below 1e-9, or (b)
    the acceptance ratio sits at its ceiling (some active row has
    ``|F_i|/S_i ~ 1``, the signature of a mechanism whose only steady state
    is on the coverage-simplex boundary), and that family carries an
    irreversible reaction that consumes sites without ever restoring them:
    such mechanisms have no steady state inside the coverage simplex
    (adsorption runs to completion), so the flux-scaled acceptance test can
    never pass there.  This is a diagnostic hint only -- it does not change
    any convergence verdict.
    """

    if model.n_adsorbates == 0 or not model._site_group_site_indices:
        return None
    vacant_np = np.asarray(vacant, dtype=float)
    if not np.all(np.isfinite(vacant_np)) or vacant_np.size == 0:
        return None
    headroom = 1.0e6 if float(tolerance) >= 1.0e-12 else 0.0
    ceiling = 1.0 / (
        max(
            float(tolerance) + headroom * float(np.finfo(np.float64).eps),
            2.2250738585072014e-308,
        )
    )
    at_ceiling = rho is not None and float(rho) >= 0.99 * ceiling
    group_ids = list(model._adsorbate_group_ids_tuple)
    site_members = model._site_group_member_indices
    stoich = np.asarray(model.network.stoichiometric_matrix, dtype=float)
    reversible = np.asarray(model.network.reversible_mask, dtype=float)
    for group_id, _site_index in enumerate(model._site_group_site_indices):
        member_vacancies = [
            vacant_np[i] for i, g in enumerate(group_ids) if g == group_id
        ]
        vacancy_collapsed = bool(member_vacancies and min(member_vacancies) < 1.0e-9)
        if not (vacancy_collapsed or at_ceiling):
            continue
        # any irreversible reaction that nets a loss of this family's site
        consumes_site = False
        for member in site_members[group_id]:
            column_sum = stoich[member, :]
            if bool(np.any((reversible < 0.5) & (column_sum < -1e-12))):
                consumes_site = True
                break
        if consumes_site:
            return (
                "vacancy coverage below 1e-9: the mechanism may have no "
                "interior steady state (irreversible adsorption without a "
                "desorption path)"
            )
    return None


def make_model_log_ratio_operator(
    model: MicrokineticModel,
    *,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    tolerance: float = 1.0e-10,
    max_iterations: int = 64,
    strict_certified: bool = False,
    step_tolerance: float | None = 1.0e-8,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """Differentiable IFT steady-state operator of one model at fixed feed.

    Returns ``solve(parameters, temperature) -> (theta_ads, theta_vac)``:
    the forward pass is the deterministic log-ratio core, the backward pass
    solves the equilibrated adjoint system ``J_z^T lambda = g`` (see
    :func:`hetkin.meanfield._log_ratio_solver.make_differentiable_steady_state`).
    Runs eagerly, under ``jax.jit`` and under ``jax.vmap``; the gas feed is
    captured fixed (its cotangent is not produced).  The returned vacancy is
    exact, so downstream rate evaluations through
    ``net_rates_array(..., theta_vacant=...)`` keep full precision.  When
    ``strict_certified`` is ``True``, uncertified steady states return
    ``NaN`` cotangents during reverse-mode AD instead of finite gradients
    from an uncertified point.

    ``step_tolerance`` is forwarded to
    :func:`hetkin.meanfield._log_ratio_solver.make_log_ratio_core`; the
    default enables dual stopping, ``None`` restores the legacy flux-only
    rule.
    """

    gas_p = model._coerce_gas_partial_pressures(gas_partial_pressures)
    closed = bool(model._closed_site_conservation)
    group_ids, n_groups = _log_ratio_site_groups(model)
    rate_terms = _log_ratio_rate_terms_fn(model)
    active_fn = _log_ratio_active_fn(model)
    core = make_log_ratio_core(
        rate_terms_fn=rate_terms,
        active_fn=active_fn,
        group_ids=jnp.asarray(group_ids),
        n_groups=n_groups,
        row_term_counts=2.0
        * jnp.sum(
            jnp.abs(
                jnp.asarray(model.network.stoichiometric_matrix)[
                    jnp.asarray(model.adsorbate_indices), :
                ]
            )
            > 0.0,
            axis=1,
        ),
        tolerance=tolerance,
        closed=closed,
        main_iterations=max(int(max_iterations), MAIN_MAX_ITERATIONS),
        stage_iterations=HOMOTOPY_STAGE_ITERATIONS,
        step_tolerance=step_tolerance,
    )
    residual_z = residual_z_of_core(
        rate_terms, jnp.asarray(group_ids), n_groups, closed=closed
    )
    solve_z = make_differentiable_steady_state(
        core=core,
        residual_z=residual_z,
        group_ids=jnp.asarray(group_ids),
        n_groups=n_groups,
        closed=closed,
        strict_certified=strict_certified,
    )

    def solve(
        parameters: ThermoKineticParameters,
        temperature: TemperatureLike | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        resolved_temperature = model.temperature if temperature is None else temperature
        resolved_params = model._resolve_kinetic_parameters(
            parameters, resolved_temperature
        )
        z_init = _log_ratio_candidate_set(
            model,
            resolved_params,
            resolved_temperature,
            gas_p,
            closed=closed,
            n_groups=n_groups,
            group_ids=group_ids,
        )
        return solve_z(
            z_init,
            jnp.asarray(resolved_temperature, dtype=float),
            gas_p,
            resolved_params,
        )

    return solve


def _solve_isochoric_steady_state(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "newton",
    max_outer_iterations: int = 48,
    pressure_tolerance: float = 1.0e-10,
) -> tuple[jax.Array, int, bool, float, str]:
    """Steady state under the isochoric pressure closure.

    Fixed-point iteration on the algebraic constraint: the surface is
    solved at the current derived pressures (inner solver always uses the
    plain ``isobaric`` path to avoid recursion), the pressures are
    re-derived from the new coverages via
    :meth:`gas_partial_pressures_from_inventory`, and the loop stops when
    both the surface residual and the pressure update are converged.

    Eager-only: under ``jit``/``vmap`` tracing the pressure update cannot
    be a control-flow decision, so traced solves fall back to the given
    pressures (documented, deterministic behaviour).
    """
    if model._gas_composition_matrix is None:
        raise ValueError(
            "isochoric pressure mode requires species_formulas so the gas "
            "element composition is known"
        )
    theta = model._project_adsorbates(model._coerce_adsorbate_coverages(initial_guess))
    # Derive the closure pressures from the current coverage (any entry
    # pressure is only a user hint in isochoric mode).
    pressures = model.gas_partial_pressures_from_inventory(theta)
    if len(model.gas_species) == 0:
        pressures = jnp.zeros((0,), dtype=float)
    total_iterations = 0
    converged = False
    residual_norm = 0.0
    for _ in range(int(max_outer_iterations)):
        theta_new, inner_iterations, inner_converged, inner_norm, _method = (
            model._solve_steady_state_coverages_with_iterations(
                initial_guess=theta,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=pressures,
                max_iterations=max_iterations,
                tolerance=tolerance,
                solver_method=solver_method,
                pressure_mode="isobaric",
            )
        )
        total_iterations += int(inner_iterations)
        pressures_new = model.gas_partial_pressures_from_inventory(theta_new)
        pressure_tiny = float(jnp.finfo(pressures.dtype).tiny)
        pressure_change = float(
            jnp.max(
                jnp.abs(pressures_new - pressures)
                / jnp.maximum(jnp.abs(pressures), pressure_tiny)
            )
        )
        theta = theta_new
        pressures = pressures_new
        residual_norm = float(inner_norm)
        # The inner theta-space solve may sit at the float64 rounding
        # floor of the residual evaluation for high-flux mechanisms;
        # accept through the same scale-invariant residual (rho) as the
        # eager steady-state solvers instead of a blind absolute
        # relaxation.
        if inner_converged:
            inner_acceptable = True
        else:
            inner_residual = model.surface_source_terms(
                theta,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=pressures,
            )
            inner_acceptable = bool(
                _scaled_residual_rho(
                    model,
                    theta,
                    inner_residual,
                    parameters=parameters,
                    temperature=temperature,
                    gas_partial_pressures=pressures,
                    tolerance=tolerance,
                )
                <= 1.0
            )
        if inner_acceptable and pressure_change <= pressure_tolerance:
            converged = True
            break
    return theta, total_iterations, converged, residual_norm, "isochoric_fixed_point"


def boltzmann_initial_guesses(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    n_guesses: int = 8,
) -> jax.Array:
    """Candidate steady-state initial guesses, Boltzmann-weighted.

    Returns an ``(n_guesses, n_adsorbates)`` array of *projected* (valid)
    coverage guesses covering: the legacy flat guess, equipartition,
    Boltzmann weighting by adsorption energy (at the model temperature and
    several over-/under-thermalised scales), near-empty and near-full
    regimes.  The solver path
    :meth:`solve_steady_state_coverages_multi_guess` vmaps the Newton
    solve across these candidates and keeps the lowest-residual result.

    ``jit``/``vmap``-compatible: only ``temperature`` / ``parameters`` are
    traced, the recipe loop is static.  ``gas_partial_pressures`` is kept
    in the signature for the caller and is not used by any recipe.
    """
    if model.n_adsorbates == 0:
        return jnp.zeros((0, 0), dtype=float)
    n = model.n_adsorbates
    n_guesses = max(int(n_guesses), 1)
    resolved_temperature = model.temperature if temperature is None else temperature
    runtime = model._runtime_parameters(parameters)
    effective = model._effective_parameters(runtime, resolved_temperature)
    energies = effective.species_energies[jnp.asarray(model.adsorbate_indices)]
    kT = K_B_EV * jnp.asarray(resolved_temperature, dtype=float)

    recipes: list[jax.Array] = []
    small = 0.05 / max(n, 1)
    recipes.append(jnp.full((n,), small, dtype=float))
    recipes.append(jnp.full((n,), 1.0 / (n + 1), dtype=float))
    energy_range = jnp.maximum(energies - jnp.min(energies), 0.0)

    def thermalized(offset_scale: float) -> jax.Array:
        weights = jnp.exp(-jnp.clip(offset_scale * energy_range / kT, 0.0, 50.0))
        return weights / (1.0 + jnp.sum(weights))

    recipes.append(thermalized(1.0))
    recipes.append(thermalized(-1.0))
    # The old "pressure-weighted Boltzmann" recipe multiplied the gas
    # pressure vector element-wise into the adsorbate energy weights under
    # ``len(pressures) == n_adsorbates`` -- a dimension/semantic mismatch
    # (gas and adsorbate orderings are unrelated) that silently produced a
    # meaningless guess whenever the counts happened to match.  It is
    # replaced by a deterministic thermalised scale with no cross-ordering
    # assumptions.
    recipes.append(thermalized(0.5))
    recipes.append(jnp.full((n,), 1.0e-4, dtype=float))
    recipes.append(jnp.full((n,), 0.4 / max(n, 1), dtype=float))
    dominant = jnp.zeros((n,), dtype=float)
    dominant = dominant.at[0].set(0.5)
    recipes.append(dominant)

    extra_scales = (0.3, 3.0, 0.1, 5.0)
    for scale in extra_scales:
        if len(recipes) >= n_guesses:
            break
        recipes.append(thermalized(scale))

    while len(recipes) < n_guesses:
        recipes.append(thermalized(1.0 + 0.5 * len(recipes)))
    recipes = recipes[:n_guesses]
    stack = jnp.stack(recipes, axis=0)
    return jax.vmap(model._project_adsorbates)(stack)


def solve_steady_state_coverages_multi_guess(
    model: MicrokineticModel,
    *,
    n_guesses: int = 8,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    refine: bool = True,
) -> tuple[jax.Array, SteadyStateSolveStatus]:
    """Steady state from the best of several Boltzmann initial guesses.

    The Newton solve (``solver_method="newton"``) is vmap'd across the
    candidate guesses produced by :meth:`boltzmann_initial_guesses`; the
    candidate with the smallest final residual (converged candidates
    strictly preferred) is selected.  With ``refine=True`` (default) the
    selected coverage is then refined with the full ``"auto"`` pipeline
    (log-space and ODE fallbacks included) for maximum robustness.

    Returns ``(theta_star, status)`` where ``status.method`` reports the
    final solver path.
    """
    guesses = model.boltzmann_initial_guesses(
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        n_guesses=n_guesses,
    )
    if initial_guess is not None:
        base = model._project_adsorbates(
            model._coerce_adsorbate_coverages(initial_guess)
        )
        guesses = jnp.concatenate([base[None, :], guesses], axis=0)

    def mapped_candidate(
        guess: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        theta, iterations, converged, residual_norm, _method = (
            model._solve_steady_state_coverages_with_iterations(
                initial_guess=guess,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
                max_iterations=max_iterations,
                tolerance=tolerance,
                solver_method="newton",
                pressure_mode="isobaric",
            )
        )
        # ``jax.vmap`` always traces the mapped body, so every element is a
        # traced array here; narrow the base solver's eager-vs-traced union
        # at this boundary.
        return (
            theta,
            cast(jax.Array, iterations),
            cast(jax.Array, converged),
            cast(jax.Array, residual_norm),
        )

    thetas, iterations, converged, norms = jax.vmap(mapped_candidate)(guesses)
    # A candidate whose traced Newton diverged (non-finite step) must be
    # excluded from selection regardless of its residual.
    finite = jnp.all(jnp.isfinite(thetas), axis=1) & jnp.isfinite(norms)
    penalty = jnp.where(converged, 0.0, 1.0e6) + jnp.where(finite, 0.0, 1.0e9)
    best = jnp.argmin(norms + penalty)
    theta_best = thetas[best]
    is_traced = isinstance(theta_best, jax.core.Tracer)
    if refine and not is_traced:
        # Refine with the full eager pipeline (seeding, log-space and ODE
        # fallbacks).  Seed from the best candidate only when it actually
        # converged (a non-converged candidate may sit at a spurious
        # traced-Newton stall point and would poison the eager path);
        # otherwise fall back to the standard default guess, which the
        # eager pipeline handles with its pseudo-transient seeding.
        seed = theta_best if bool(finite[best] and converged[best]) else None
        return model.solve_steady_state_coverages_with_status(
            initial_guess=seed,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method="auto",
            pressure_mode=model.pressure_mode,
        )
    status = SteadyStateSolveStatus(
        converged=converged[best],
        residual_norm=norms[best],
        iterations=iterations[best],
        method="multi_guess",
        message=f"best of {int(guesses.shape[0])} multi-guess candidates",
    )
    return theta_best, status


def _solve_steady_state_ptc(
    model: MicrokineticModel,
    *,
    initial_guess: jax.Array,
    parameters: ThermoKineticParameters,
    temperature: jax.Array,
    gas_partial_pressures: jax.Array,
    max_iterations: int = 120,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX Switched-Evolution-Relaxation Pseudo-Transient Continuation."""
    theta0 = model._project_adsorbates(jnp.asarray(initial_guess, dtype=float))
    n_ads = int(theta0.shape[0])
    if n_ads == 0:
        return (
            theta0,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(True),
            jnp.asarray(0.0, dtype=float),
        )

    eye = jnp.eye(n_ads, dtype=float)
    max_iters = jnp.asarray(max(int(max_iterations), 96), dtype=jnp.int32)
    alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02, 0.005), dtype=float)

    def residual_fn(th: jax.Array) -> jax.Array:
        return model.surface_source_terms(
            th,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )

    def rho_at(th: jax.Array, f_val: jax.Array) -> jax.Array:
        return _scaled_residual_rho(
            model,
            th,
            f_val,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )

    f0 = residual_fn(theta0)
    norm0 = jnp.linalg.norm(f0)
    rho0 = rho_at(theta0, f0)
    dt0 = 1.0e-2 / jnp.maximum(norm0, 1.0)
    conv0 = (rho0 <= 1.0) & jnp.all(jnp.isfinite(f0))

    def cond_fn(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        iteration, _, _, _, _, conv = carry
        return (iteration < max_iters) & (~conv)

    def body_fn(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        iteration, th, f_val, cur_rho, dt, _ = carry
        jac = jax.jacfwd(residual_fn)(th)
        lhs = eye / dt - jac
        step = jnp.linalg.solve(lhs, f_val)
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

        def eval_alpha(alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            cand = model._project_adsorbates(th + alpha * step)
            fc = residual_fn(cand)
            rc = rho_at(cand, fc)
            valid_rc = (
                jnp.isfinite(rc)
                & jnp.all(jnp.isfinite(cand))
                & jnp.all(jnp.isfinite(fc))
            )
            return jnp.where(valid_rc, rc, jnp.inf), cand, fc

        rcs, cs, fcs = jax.vmap(eval_alpha)(alphas)
        scores = _candidate_scores(
            model,
            cs,
            fcs,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )
        best_idx = jnp.argmin(scores)
        cand_th = cs[best_idx]
        cand_f = fcs[best_idx]
        cand_rho = rcs[best_idx]
        improved = _is_better_state(
            cand_rho,
            cur_rho,
            jnp.linalg.norm(cand_f),
            jnp.linalg.norm(f_val),
            tolerance=tolerance,
        )
        next_th = jnp.where(improved, cand_th, th)
        next_f = jnp.where(improved, cand_f, f_val)
        next_rho = jnp.where(improved, cand_rho, cur_rho)
        ratio = cur_rho / jnp.maximum(next_rho, 1.0e-30)
        grown_dt = jnp.clip(dt * jnp.clip(ratio, 1.1, 10.0), 1.0e-14, 1.0e12)
        next_dt = jnp.where(improved, grown_dt, jnp.maximum(dt * 0.2, 1.0e-16))
        is_conv = (next_rho <= 1.0) & jnp.all(jnp.isfinite(next_th))
        return iteration + 1, next_th, next_f, next_rho, next_dt, is_conv

    it_f, th_f, f_f, _rho_f, _dt_f, conv_f = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (jnp.asarray(0, dtype=jnp.int32), theta0, f0, rho0, dt0, conv0),
    )
    return th_f, it_f, conv_f, jnp.linalg.norm(f_f)


def _run_jitted_ptc(
    model: MicrokineticModel,
    initial_guess: jax.Array,
    *,
    parameters: ThermoKineticParameters,
    temperature: TemperatureLike,
    gas_partial_pressures: jax.Array,
    max_iterations: int = 120,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Cached @jax.jit entrypoint for :meth:`_solve_steady_state_ptc`."""
    p_leaves, p_treedef = jax.tree_util.tree_flatten(parameters)
    ptc_cache = getattr(model, "_ptc_jit_cache", None)
    if ptc_cache is None:
        ptc_cache = model._ptc_jit_cache = BoundedIdentityCache(maxsize=64)
    key = (p_treedef, int(max_iterations), float(tolerance))
    compiled = ptc_cache.get(key)
    if compiled is None:

        @jax.jit
        def _solve_ptc_cached(
            th_in: jax.Array,
            p_in: tuple[Any, ...],
            t_in: jax.Array,
            g_in: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            prms = jax.tree_util.tree_unflatten(p_treedef, p_in)
            return model._solve_steady_state_ptc(
                initial_guess=th_in,
                parameters=prms,
                temperature=t_in,
                gas_partial_pressures=g_in,
                max_iterations=int(max_iterations),
                tolerance=float(tolerance),
            )

        ptc_cache.set(key, _solve_ptc_cached, tracked_objects=(model,))
        compiled = _solve_ptc_cached
    return cast(
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        compiled(
            jnp.asarray(initial_guess, dtype=float),
            tuple(p_leaves),
            jnp.asarray(temperature, dtype=float),
            jnp.asarray(gas_partial_pressures, dtype=float),
        ),
    )


def _newton_update(
    model: MicrokineticModel,
    theta_ads: jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, jax.Array]:
    residual = model.surface_source_terms(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    if model.n_adsorbates == 0:
        return theta_ads, residual
    jacobian = jax.jacfwd(
        lambda state: model.surface_source_terms(
            state,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
    )(theta_ads)
    # Scale-relative Tikhonov damping: an absolute 1e-8 is simultaneously
    # zero next to stiff Jacobians (entries ~1e12+, so Newton ran
    # undamped) and dominant next to tiny ones (~1e-10, over-damped).
    # max(|J|max, 1) keeps the floor at 1e-8 for O(1) problems while
    # making the damping proportional everywhere else.
    scale = jnp.maximum(jnp.max(jnp.abs(jacobian)), 1.0)
    if model.n_adsorbates == 1:
        diag_sign = jnp.where(jacobian[0, 0] > 0.0, 1.0, -1.0)
        curvature = jacobian[0, 0] + diag_sign * 1.0e-8 * scale
        step = jnp.asarray([-residual[0] / curvature], dtype=float)
    elif model.n_adsorbates == 2:
        diag_signs = jnp.where(jnp.diag(jacobian) > 0.0, 1.0, -1.0)
        regularized = jacobian + jnp.diag(diag_signs * (1.0e-8 * scale))
        a, b = regularized[0, 0], regularized[0, 1]
        c, d = regularized[1, 0], regularized[1, 1]
        determinant = a * d - b * c
        # Zero-determinant guard: near-singular systems would produce an
        # infinite/hand-inverted step that poisons every line-search
        # candidate, so fall back to the least-squares (minimum-norm)
        # step when the determinant is at the cancellation floor of its
        # own terms.
        determinant_floor = float(np.finfo(np.float64).eps) * jnp.maximum(
            jnp.abs(a * d) + jnp.abs(b * c), 1.0e-300
        )
        inverse = jnp.asarray(
            [
                [d, -b],
                [-c, a],
            ],
            dtype=float,
        ) / jnp.where(jnp.abs(determinant) > determinant_floor, determinant, 1.0)
        inverse_step = -(inverse @ residual)
        least_squares_step = -jnp.linalg.lstsq(regularized, residual, rcond=1.0e-12)[0]
        step = jnp.where(
            jnp.abs(determinant) > determinant_floor, inverse_step, least_squares_step
        )
    else:
        # True Newton step with sign-preserving diagonal regularisation so
        # dissipative eigenvalues/diagonals (<= 0) are pushed away from 0
        # instead of being cancelled towards singularity.
        diag_signs = jnp.where(jnp.diag(jacobian) > 0.0, 1.0, -1.0)
        regularized = jacobian + jnp.diag(diag_signs * (1.0e-8 * scale))
        step = jnp.linalg.solve(regularized, -residual)
    trial_scales = jnp.asarray([1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 1.0e-3], dtype=float)
    candidates = jax.vmap(
        lambda scale: model._project_adsorbates(theta_ads + scale * step)
    )(trial_scales)
    candidate_residuals = jax.vmap(
        lambda state: model.surface_source_terms(
            state,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
    )(candidates)
    scores = _candidate_scores(
        model,
        candidates,
        candidate_residuals,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        tolerance=tolerance,
    )
    best_index = jnp.argmin(scores)
    candidate = candidates[best_index]
    return candidate, residual


def _pseudo_transient_seed(
    model: MicrokineticModel,
    theta_ads: jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    final_time: float = 1.0e-3,
) -> jax.Array:
    """Relax stiff initial guesses before Newton iteration."""

    if model.n_adsorbates == 0:
        return theta_ads
    try:
        solution = model.integrate_transient(
            final_time=final_time,
            num_points=16,
            max_steps=_PSEUDO_TRANSIENT_MAX_STEPS,
            initial_coverages=theta_ads,
            parameters=parameters,
            gas_partial_pressures=gas_partial_pressures,
            temperature=temperature,
            throw=False,
        )
    except (RuntimeError, ValueError, TypeError, ArithmeticError):
        # A stiff network can exhaust the step budget while seeding. The
        # seed is only a starting point for Newton, so keep the iterate we
        # already have instead of propagating the failure.
        logger.debug(
            "pseudo-transient seed exhausted its step budget; "
            "starting Newton from the provided iterate",
            exc_info=True,
        )
        return model._project_adsorbates(theta_ads)
    theta_last = solution.adsorbate_coverages[-1]
    jax.block_until_ready(theta_last)  # surface deferred device errors here
    return model._project_adsorbates(theta_last)


def _solve_steady_state_coverages_full(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "auto",
    pressure_mode: str | None = None,
    step_tolerance: float | None = 1.0e-8,
) -> _FullSolve:
    """Dispatch every solver method, returning the full diagnostic record.

    ``"auto"`` / ``"log_ptc_newton"`` run the log-ratio core (their ``rho``
    is evaluated on the analytic ``(theta_ads(z), theta_*(z))`` coordinates
    and the exact vacancy / log-ratios / reachability mask / equilibrated
    condition number travel with the result).  Every legacy method keeps its
    historical behaviour; its ``rho`` is recomputed from the truncated theta
    state exactly as ``solve_steady_state_coverages_with_status`` always
    did, and the log-ratio diagnostic fields stay ``None``.

    ``step_tolerance`` is forwarded to the log-ratio core (dual stopping);
    ``None`` restores its legacy flux-only convergence rule.  Legacy solvers
    are unaffected by the parameter.
    """

    mode = (
        model.pressure_mode
        if pressure_mode is None
        else str(pressure_mode).strip().lower()
    )
    if solver_method in _LOG_RATIO_SOLVER_METHODS and mode != "isochoric":
        return _solve_log_ratio_steady_state_full(
            model,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            step_tolerance=step_tolerance,
        )
    theta, iterations, converged, residual_norm, method = (
        model._solve_steady_state_coverages_with_iterations(
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode=pressure_mode,
            step_tolerance=step_tolerance,
        )
    )
    scaled_residual = _scaled_residual_rho(
        model,
        theta,
        model.surface_source_terms(
            theta,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        ),
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        tolerance=tolerance,
    )
    return _FullSolve(
        theta=theta,
        iterations=iterations,
        converged=converged,
        residual_norm=residual_norm,
        method=method,
        scaled_residual=scaled_residual,
    )


def solve_steady_state_coverages(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "auto",
    pressure_mode: str | None = None,
    step_tolerance: float | None = 1.0e-8,
) -> jax.Array:
    """Solve the adsorbate steady state with a damped Newton loop.

    ``solver_method`` selects the iteration scheme:

    - ``"auto"`` (default): the log-ratio PTC-Newton core with the
      deterministic inverse-temperature homotopy budget (see
      :func:`_solve_log_ratio_steady_state_full`).  No wall-clock ODE
      fallback exists on this path, so solves are bitwise reproducible and
      ``jit``/``vmap``-safe.
    - ``"log_ptc_newton"``: explicit name of the same engine.
    - ``"newton"``: legacy theta-space damped Newton only.
    - ``"log_newton"``: legacy softmax (exponential numbers) parameterisation.
    - ``"numbers_squared"`` / ``"numbers_exponential"``: legacy CatMAP-style
      numbers parameterisation (``theta_i = x_i**2 / sum x_j**2`` or
      ``theta_i = e**x_i / sum e**x_j``) with a Moore-Penrose pseudo-inverse
      Newton step.
    - ``"robust"`` / ``"trust_region"``: legacy pseudo-transient continuation
      followed by damped trust-region Newton with least-squares fallback.

    ``pressure_mode`` selects the isobaric (fixed partial pressures) or
    isochoric (closed gas-element inventory, pressures derived from the
    coverages) closure; ``None`` uses the model's configured mode.

    ``step_tolerance`` is the second, dual stopping test of the log-ratio
    core: besides the flux-scaled residual test (``rho <= 1``), the scaled
    undamped log-ratio Newton step at the returned state must have infinity
    norm at most ``step_tolerance``.  The default (``1e-8``) certifies a
    locally quadratic root; ``None`` restores the legacy flux-only rule.
    Legacy ``solver_method`` values other than the log-ratio core are not
    affected by this parameter.

    Backward-compatible status-less variant: it still returns only the
    coverages, but in eager mode an *unconverged* solve now emits a
    ``RuntimeWarning`` naming both the absolute residual norm and the
    scale-invariant residual (``rho``) together with the effective method,
    instead of returning silently.  Callers that need the status in
    numeric form should use
    :meth:`solve_steady_state_coverages_with_status`.
    """

    full = _solve_steady_state_coverages_full(
        model,
        initial_guess=initial_guess,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        max_iterations=max_iterations,
        tolerance=tolerance,
        solver_method=solver_method,
        pressure_mode=pressure_mode,
        step_tolerance=step_tolerance,
    )
    theta_star = full.theta
    iterations = full.iterations
    converged = full.converged
    residual_norm = full.residual_norm
    method = full.method
    if (
        not isinstance(theta_star, jax.core.Tracer)
        and not isinstance(residual_norm, jax.core.Tracer)
        and not bool(converged)
    ):
        residual_value = float(residual_norm)
        rho = float(full.scaled_residual)
        step_text = (
            ""
            if full.newton_step_norm is None
            else f", Newton step norm {float(full.newton_step_norm):.3e}"
        )
        hint_text = (
            f"; {full.non_convergence_hint}" if full.non_convergence_hint else ""
        )
        warnings.warn(
            f"steady-state solve did not converge (method={method!r}, "
            f"iterations={int(iterations)}): absolute residual norm "
            f"{residual_value:.3e}, scaled residual rho={rho:.3e} (target "
            f"rho <= 1 at tolerance {float(tolerance):.3e}){step_text}{hint_text}; the returned "
            f"coverages are NOT verified steady-state values. Use "
            f"solve_steady_state_coverages_with_status for the full status.",
            RuntimeWarning,
            stacklevel=2,
        )
    return theta_star


def solve_steady_state_coverages_with_status(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "auto",
    pressure_mode: str | None = None,
    step_tolerance: float | None = 1.0e-8,
) -> tuple[jax.Array, SteadyStateSolveStatus]:
    """Solve the adsorbate steady state and return explicit convergence status.

    Identical solve to :meth:`solve_steady_state_coverages`; the only
    difference is the return value: ``(theta_star, status)`` where
    ``status`` carries ``converged``, the absolute ``residual_norm``, the
    scale-invariant ``scaled_residual`` (rho: ``<= 1`` means every surface
    equation's net rate is within ``tolerance`` of its own gross flux),
    ``iterations``, the effective ``method``, and a human-readable
    ``message``.  ``status`` is a strict
    :class:`SteadyStateSolveStatus` subclass
    (:class:`ScaledSteadyStateSolveStatus`), so existing consumers of the
    ``(theta, status)`` tuple and of the base fields keep working.  Under
    ``jit``/``vmap`` tracing the numeric status fields are returned as raw
    traced arrays (the dataclass is registered as a JAX pytree).

    Dual stopping (``step_tolerance``, default ``1e-8``): the log-ratio
    core certifies a state only when **both** the Eq. 4 flux-scaled residual
    test (``scaled_residual <= 1``) and the scaled undamped log-ratio Newton
    step infinity norm (``newton_step_norm``, ``||J_z^{-1} F||_inf`` from the
    equilibrated solve with no line search or step cap) are satisfied.
    ``step_tolerance=None`` disables the second test and restores the legacy
    flux-only stopping rule; ``newton_step_norm`` is still populated as a
    diagnostic.  The returned ``status.newton_step_norm`` always refers to
    the returned state.
    """

    full = _solve_steady_state_coverages_full(
        model,
        initial_guess=initial_guess,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        max_iterations=max_iterations,
        tolerance=tolerance,
        solver_method=solver_method,
        pressure_mode=pressure_mode,
        step_tolerance=step_tolerance,
    )
    theta_star = full.theta
    iterations = full.iterations
    converged = full.converged
    residual_norm = full.residual_norm
    method = full.method
    # The scale-invariant residual rho of the returned state: for the
    # log-ratio core it is the analytic-coordinate value from the solve;
    # legacy paths carry the theta-space recomputation (unchanged).
    scaled_residual: float | jax.Array | None = full.scaled_residual
    # Under ``jax.grad`` the AD linearization re-runs this solve with the
    # loop counter concretised as an AD dead value: ``iterations`` comes
    # back as a plain concrete ArrayImpl while ``residual_norm`` /
    # ``converged`` are still tracers.  A guard keyed on ``iterations``
    # alone would therefore enter the eager branch and crash on
    # ``float(tracer)``.  Key the branch on the residual (the quantity
    # through which gradients actually flow) and, as a belt-and-braces
    # fallback, downgrade to the traced status form if concretisation
    # still fails for any exotic tracing shape.
    if isinstance(residual_norm, jax.core.Tracer) or isinstance(
        iterations, jax.core.Tracer
    ):
        status = ScaledSteadyStateSolveStatus(
            converged=converged,
            residual_norm=residual_norm,
            iterations=iterations,
            method=method,
            scaled_residual=scaled_residual,
            log_ratios=full.log_ratios,
            vacant_coverages=full.vacant_coverages,
            active_mask=full.active_mask,
            equilibrated_condition_number=full.equilibrated_condition_number,
            strict_scaled_residual=full.strict_scaled_residual,
            n_homotopy_stages=full.n_homotopy_stages,
            newton_step_norm=full.newton_step_norm,
        )
    else:
        try:
            iters = int(iterations)
            residual = None if residual_norm is None else float(residual_norm)
            converged_value = bool(converged)
            rho_value: float | None = (
                None if scaled_residual is None else float(scaled_residual)
            )
            strict_value = (
                None
                if full.strict_scaled_residual is None
                else float(full.strict_scaled_residual)
            )
            cond_value = (
                None
                if full.equilibrated_condition_number is None
                else float(full.equilibrated_condition_number)
            )
            stages_value = (
                None if full.n_homotopy_stages is None else int(full.n_homotopy_stages)
            )
            step_value = (
                None if full.newton_step_norm is None else float(full.newton_step_norm)
            )
        except (jax.errors.ConcretizationTypeError, TypeError):
            status = ScaledSteadyStateSolveStatus(
                converged=converged,
                residual_norm=residual_norm,
                iterations=iterations,
                method=method,
                scaled_residual=scaled_residual,
                log_ratios=full.log_ratios,
                vacant_coverages=full.vacant_coverages,
                active_mask=full.active_mask,
                equilibrated_condition_number=full.equilibrated_condition_number,
                strict_scaled_residual=full.strict_scaled_residual,
                n_homotopy_stages=full.n_homotopy_stages,
                newton_step_norm=full.newton_step_norm,
            )
        else:
            message = ""
            if not converged_value:
                residual_text = "unknown" if residual is None else f"{residual:.3e}"
                rho_text = "unknown" if rho_value is None else f"{rho_value:.3e}"
                step_text = "unknown" if step_value is None else f"{step_value:.3e}"
                message = (
                    f"solver did not converge after {iters} iterations "
                    f"(residual norm {residual_text}, scaled residual rho "
                    f"{rho_text} > 1 at tolerance {tolerance:.3e}, Newton step "
                    f"norm {step_text} vs step_tolerance {step_tolerance})"
                )
                if full.non_convergence_hint:
                    message = f"{message}; {full.non_convergence_hint}"
            status = ScaledSteadyStateSolveStatus(
                converged=converged_value,
                residual_norm=residual,
                iterations=iters,
                method=method,
                message=message,
                scaled_residual=rho_value,
                log_ratios=full.log_ratios,
                vacant_coverages=full.vacant_coverages,
                active_mask=full.active_mask,
                equilibrated_condition_number=cond_value,
                strict_scaled_residual=strict_value,
                n_homotopy_stages=stages_value,
                newton_step_norm=step_value,
            )
    if not isinstance(theta_star, jax.core.Tracer) and not isinstance(
        residual_norm, jax.core.Tracer
    ):
        stability = model.stability_diagnostics(
            theta_star,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        status = dataclasses.replace(
            status,
            dynamically_stable=bool(stability["dynamically_stable"]),
            leading_jacobian_eigenvalue=float(stability["leading_jacobian_eigenvalue"]),
            jacobian_condition_number=float(stability["jacobian_condition_number"]),
            jacobian_rank=int(stability["jacobian_rank"]),
        )
    return theta_star, status


def _solve_robust_steady_state(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 100,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, int, bool, float, str]:
    """Pseudo-transient seed followed by damped trust-region Newton.

    This eager strategy is deliberately additive: the established Newton,
    log-space, and numbers-space paths remain untouched.  The trust radius
    and residual-decreasing line search prevent a singular Jacobian from
    producing an invalid coverage update; least-squares is used for rank
    deficient systems.
    """

    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float), 0, True, 0.0, "robust"
    resolved_temperature = model.temperature if temperature is None else temperature
    resolved_params = model._resolve_kinetic_parameters(
        parameters, resolved_temperature
    )
    gas_p = model._coerce_gas_partial_pressures(gas_partial_pressures)
    theta0 = model._project_adsorbates(model._coerce_adsorbate_coverages(initial_guess))

    # Try pure-JAX PTC first instead of slow Diffrax seeding; only fall back to
    # Diffrax seeding if pure-JAX PTC does not reach tolerance.
    ptc_th, ptc_it, ptc_conv, ptc_norm = model._run_jitted_ptc(
        theta0,
        parameters=resolved_params,
        temperature=resolved_temperature,
        gas_partial_pressures=gas_p,
        max_iterations=max(int(max_iterations), 120),
        tolerance=tolerance,
    )
    if bool(ptc_conv):
        return ptc_th, int(ptc_it), True, float(ptc_norm), "robust_ptc"

    theta = (
        ptc_th
        if float(ptc_norm)
        < float(
            jnp.linalg.norm(
                model.surface_source_terms(
                    theta0,
                    parameters=resolved_params,
                    temperature=resolved_temperature,
                    gas_partial_pressures=gas_p,
                )
            )
        )
        else theta0
    )

    def _rho_at(th: jax.Array) -> float:
        residual = model.surface_source_terms(
            th,
            parameters=resolved_params,
            temperature=resolved_temperature,
            gas_partial_pressures=gas_p,
        )
        return float(
            _scaled_residual_rho(
                model,
                th,
                residual,
                parameters=resolved_params,
                temperature=resolved_temperature,
                gas_partial_pressures=gas_p,
                tolerance=tolerance,
            )
        )

    best_rho = _rho_at(theta)
    best_norm = float(
        jnp.linalg.norm(
            model.surface_source_terms(
                theta,
                parameters=resolved_params,
                temperature=resolved_temperature,
                gas_partial_pressures=gas_p,
            )
        )
    )
    iterations = 0
    if best_rho > 1.0:
        for final_time in _ODE_FALLBACK_FINAL_TIMES:
            try:
                seeded = model._pseudo_transient_seed(
                    theta,
                    parameters=resolved_params,
                    temperature=resolved_temperature,
                    gas_partial_pressures=gas_p,
                    final_time=final_time,
                )
                seeded_residual = model.surface_source_terms(
                    seeded,
                    parameters=resolved_params,
                    temperature=resolved_temperature,
                    gas_partial_pressures=gas_p,
                )
                seeded_norm = float(jnp.linalg.norm(seeded_residual))
                seeded_rho = float(
                    _scaled_residual_rho(
                        model,
                        seeded,
                        seeded_residual,
                        parameters=resolved_params,
                        temperature=resolved_temperature,
                        gas_partial_pressures=gas_p,
                        tolerance=tolerance,
                    )
                )
                if seeded_rho < best_rho:
                    theta, best_norm, best_rho = seeded, seeded_norm, seeded_rho
                if best_rho <= 1.0:
                    return theta, iterations, True, best_norm, "robust_ptc"
            except (RuntimeError, ValueError, TypeError, ArithmeticError):
                logger.debug("robust pseudo-transient seed failed", exc_info=True)

    p_leaves, p_treedef = jax.tree_util.tree_flatten(resolved_params)
    step_cache = getattr(model, "_robust_step_jit_cache", None)
    if step_cache is None:
        step_cache = model._robust_step_jit_cache = BoundedIdentityCache(maxsize=64)
    jitted_step = step_cache.get(p_treedef)
    if jitted_step is None:
        scales = jnp.asarray([0.5**k for k in range(14)], dtype=float)

        @jax.jit
        def _robust_step(
            th_in: jax.Array,
            tr_in: jax.Array,
            p_in: tuple[Any, ...],
            t_in: jax.Array,
            g_in: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            prms = jax.tree_util.tree_unflatten(p_treedef, p_in)
            res = model.surface_source_terms(
                th_in, parameters=prms, temperature=t_in, gas_partial_pressures=g_in
            )
            norm_v = jnp.linalg.norm(res)
            rho_v = _scaled_residual_rho(
                model,
                th_in,
                res,
                parameters=prms,
                temperature=t_in,
                gas_partial_pressures=g_in,
                tolerance=tolerance,
            )
            jac = jax.jacfwd(
                lambda s: model.surface_source_terms(
                    s, parameters=prms, temperature=t_in, gas_partial_pressures=g_in
                )
            )(th_in)
            sv = jnp.linalg.svd(jac, compute_uv=False)
            min_sv = jnp.min(sv) if sv.size else jnp.asarray(1.0, dtype=float)
            stp = jnp.linalg.lstsq(jac, -res, rcond=1.0e-12)[0]
            stp_n = jnp.linalg.norm(stp)
            stp = jnp.where(
                stp_n > tr_in, stp * (tr_in / jnp.maximum(stp_n, _EPS)), stp
            )

            def _eval_cand(alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                cand = model._project_adsorbates(th_in + alpha * stp)
                cr = model.surface_source_terms(
                    cand, parameters=prms, temperature=t_in, gas_partial_pressures=g_in
                )
                # Rank trial steps by the same scale-invariant residual that
                # defines convergence. Ranking by the absolute norm stalls at
                # the round-off floor, where the step that removes the last
                # relative imbalance of one row slightly raises the absolute
                # norm of another and is rejected.
                crho = _scaled_residual_rho(
                    model,
                    cand,
                    cr,
                    parameters=prms,
                    temperature=t_in,
                    gas_partial_pressures=g_in,
                    tolerance=tolerance,
                )
                cnorm = jnp.linalg.norm(cr)
                finite = jnp.all(jnp.isfinite(cr)) & jnp.all(jnp.isfinite(cand))
                return (
                    cand,
                    jnp.where(finite, crho, jnp.inf),
                    jnp.where(finite, cnorm, jnp.inf),
                )

            cands, crhos, cnorms = jax.vmap(_eval_cand)(scales)
            ok = jax.vmap(
                lambda r_val, n_val: _is_better_state(
                    r_val, rho_v, n_val, norm_v, tolerance=tolerance
                )
            )(crhos, cnorms)
            first_ok = jnp.argmax(ok)
            accepted = jnp.any(ok)
            next_th = jnp.where(accepted, cands[first_ok], th_in)
            next_tr = jnp.where(accepted, jnp.minimum(10.0, tr_in * 1.5), tr_in * 0.25)
            next_tr = jnp.where(min_sv < 1.0e-12, jnp.minimum(next_tr, 0.25), next_tr)
            return (
                next_th,
                next_tr,
                norm_v,
                rho_v,
                jnp.all(jnp.isfinite(stp)) & accepted,
            )

        step_cache.set(p_treedef, _robust_step, tracked_objects=(model,))
        jitted_step = _robust_step

    trust_radius = jnp.asarray(1.0, dtype=float)
    temp_arr = jnp.asarray(resolved_temperature, dtype=float)
    for _ in range(int(max_iterations)):
        next_th, next_tr, _norm_v, rho_v, ok_or_acc = jitted_step(
            theta, trust_radius, tuple(p_leaves), temp_arr, gas_p
        )
        if float(rho_v) <= 1.0:
            norm = float(_norm_v)
            return theta, iterations, True, norm, "robust"
        iterations += 1
        if not bool(ok_or_acc) and float(next_tr) < 1.0e-10:
            return theta, iterations, False, float(_norm_v), "robust_stalled"
        theta = next_th
        trust_radius = next_tr

    final_res = model.surface_source_terms(
        theta,
        parameters=resolved_params,
        temperature=resolved_temperature,
        gas_partial_pressures=gas_p,
    )
    final_norm = float(jnp.linalg.norm(final_res))
    final_rho = float(
        _scaled_residual_rho(
            model,
            theta,
            final_res,
            parameters=resolved_params,
            temperature=resolved_temperature,
            gas_partial_pressures=gas_p,
            tolerance=tolerance,
        )
    )
    return theta, iterations, final_rho <= 1.0, final_norm, "robust"


def _build_eager_theta_newton_kernel(
    model: MicrokineticModel,
    *,
    p_treedef: Any,
    max_iterations: int,
    tolerance: float,
) -> Any:
    newton_cache = getattr(model, "_theta_newton_jit_cache", None)
    if newton_cache is None:
        newton_cache = model._theta_newton_jit_cache = BoundedIdentityCache(maxsize=64)
    n_key = (p_treedef, int(max_iterations), float(tolerance))
    cached = newton_cache.get(n_key)
    if cached is not None:
        return cached

    max_iters_arr = jnp.asarray(int(max_iterations), dtype=jnp.int32)
    tol_arr = jnp.asarray(float(tolerance), dtype=float)
    stall_patience = jnp.asarray(_NEWTON_STALL_PATIENCE, dtype=jnp.int32)

    @jax.jit
    def _run_theta_newton(
        th_init: jax.Array,
        p_in: tuple[Any, ...],
        t_in: jax.Array,
        g_in: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        prms = jax.tree_util.tree_unflatten(p_treedef, p_in)

        def rho_at(th: jax.Array, r: jax.Array) -> jax.Array:
            return _scaled_residual_rho(
                model,
                th,
                r,
                parameters=prms,
                temperature=t_in,
                gas_partial_pressures=g_in,
                tolerance=tolerance,
            )

        r0 = model.surface_source_terms(
            th_init, parameters=prms, temperature=t_in, gas_partial_pressures=g_in
        )
        n0 = jnp.linalg.norm(r0)
        rho0 = rho_at(th_init, r0)
        alive0 = jnp.isfinite(n0) & (rho0 > 1.0)

        def _cond(carry: tuple[Any, ...]) -> jax.Array:
            it, _th, _bth, _bn, _brho, _stall, alive = carry
            return cast(jax.Array, (it < max_iters_arr) & alive)

        def _body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
            it, th_c, b_th, b_norm, b_rho, stall, _alive = carry
            nxt_th, _ = model._newton_update(
                th_c,
                parameters=prms,
                temperature=t_in,
                gas_partial_pressures=g_in,
                tolerance=tolerance,
            )
            nxt_r = model.surface_source_terms(
                nxt_th, parameters=prms, temperature=t_in, gas_partial_pressures=g_in
            )
            nxt_n = jnp.linalg.norm(nxt_r)
            nxt_rho = rho_at(nxt_th, nxt_r)
            improved = _is_better_state(
                nxt_rho, b_rho, nxt_n, b_norm, tolerance=tolerance
            )
            nb_th = jnp.where(improved, nxt_th, b_th)
            nb_norm = jnp.where(improved, nxt_n, b_norm)
            nb_rho = jnp.where(improved, nxt_rho, b_rho)
            stalled = ~improved
            nb_stall = jnp.where(stalled, stall + 1, jnp.asarray(0, dtype=jnp.int32))
            keep_going = (
                jnp.isfinite(nxt_rho) & (nb_rho > 1.0) & (nb_stall < stall_patience)
            )
            return it + 1, nxt_th, nb_th, nb_norm, nb_rho, nb_stall, keep_going

        iters, _, best_th, best_n, best_rho, _, _ = jax.lax.while_loop(
            _cond,
            _body,
            (
                jnp.asarray(0, dtype=jnp.int32),
                th_init,
                th_init,
                n0,
                rho0,
                jnp.asarray(0, dtype=jnp.int32),
                alive0,
            ),
        )
        conv_rho = (best_rho <= 1.0) & jnp.all(jnp.isfinite(best_th))
        conv_abs = (best_n <= tol_arr) & jnp.all(jnp.isfinite(best_th))
        return best_th, iters, conv_rho, conv_abs, best_n

    newton_cache.set(n_key, _run_theta_newton, tracked_objects=(model,))
    return _run_theta_newton


def _solve_steady_state_coverages_with_iterations(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "auto",
    pressure_mode: str | None = None,
    step_tolerance: float | None = 1.0e-8,
) -> tuple[jax.Array, int | jax.Array, bool | jax.Array, float | jax.Array, str]:
    """Solve the adsorbate steady state and return (theta, iterations, converged, residual_norm, method)."""

    mode = (
        model.pressure_mode
        if pressure_mode is None
        else str(pressure_mode).strip().lower()
    )
    if mode not in _PRESSURE_MODES:
        raise ValueError(
            f"pressure_mode must be one of {sorted(_PRESSURE_MODES)} (got {mode!r})"
        )
    if mode == "isochoric":
        if any(
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree_util.tree_leaves(
                (initial_guess, parameters, temperature, gas_partial_pressures)
            )
        ):
            logger.debug(
                "isochoric pressure closure skipped under tracing; using given pressures"
            )
            mode = "isobaric"
        else:
            return model._solve_isochoric_steady_state(
                initial_guess=initial_guess,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
                max_iterations=max_iterations,
                tolerance=tolerance,
                solver_method=solver_method,
            )

    if solver_method in _LOG_RATIO_SOLVER_METHODS:
        # Post-review default engine: log-ratio PTC-Newton with the
        # deterministic homotopy budget.  No ODE fallback, no wall clock.
        full = _solve_log_ratio_steady_state_full(
            model,
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            step_tolerance=step_tolerance,
        )
        return (
            full.theta,
            full.iterations,
            full.converged,
            full.residual_norm,
            full.method,
        )

    if solver_method in {"robust", "trust_region"}:
        return model._solve_robust_steady_state(
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
    if solver_method == "log_newton":
        return model._solve_log_space_steady_state(
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
    if solver_method in _NUMBERS_SOLVER_METHODS:
        numbers_mode = (
            "squared" if solver_method == "numbers_squared" else "exponential"
        )
        return model._solve_numbers_steady_state(
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            mode=numbers_mode,
        )

    if (
        initial_guess is not None
        and not isinstance(initial_guess, jax.Array)
        and not isinstance(initial_guess, jax.core.Tracer)
        and all(
            float(value) == 0.0
            for value in (
                initial_guess.values()
                if isinstance(initial_guess, Mapping)
                else initial_guess
            )
        )
    ):
        initial_guess = None
    theta0 = model._project_adsorbates(model._coerce_adsorbate_coverages(initial_guess))
    is_traced = any(
        isinstance(leaf, jax.core.Tracer)
        for leaf in jax.tree_util.tree_leaves(
            (theta0, parameters, temperature, gas_partial_pressures)
        )
    )

    if not is_traced:
        if model.n_adsorbates == 0:
            return theta0, 0, True, 0.0, "newton"
        resolved_temperature = model.temperature if temperature is None else temperature
        resolved_params = model._resolve_kinetic_parameters(
            parameters, resolved_temperature
        )
        gas_p = model._coerce_gas_partial_pressures(gas_partial_pressures)
        p_leaves, p_treedef = jax.tree_util.tree_flatten(resolved_params)
        jitted_newton = _build_eager_theta_newton_kernel(
            model,
            p_treedef=p_treedef,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        temp_arr = jnp.asarray(resolved_temperature, dtype=float)
        theta_star, it_jax, conv_rho, conv_abs, norm_jax = jitted_newton(
            theta0, tuple(p_leaves), temp_arr, gas_p
        )
        iterations = int(it_jax)
        newton_residual_norm = float(norm_jax)
        if bool(conv_rho):
            return (
                theta_star,
                iterations,
                True,
                newton_residual_norm,
                "newton" if bool(conv_abs) else "newton_flux_scale",
            )
        # Legacy ``"newton"`` has no fallback chain: the log-ratio core owns
        # the ``auto`` path, and this branch reports its non-convergence.
        return theta_star, iterations, False, newton_residual_norm, "newton"

    initial_residual = model.surface_source_terms(
        theta0,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    initial_rho = _scaled_residual_rho(
        model,
        theta0,
        initial_residual,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        tolerance=tolerance,
    )

    def cond_fn(carry: tuple[int, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        iteration, _, _, rho = carry
        return cast(jax.Array, (iteration < max_iterations) & (rho > 1.0))

    def body_fn(
        carry: tuple[int, jax.Array, jax.Array, jax.Array],
    ) -> tuple[int, jax.Array, jax.Array, jax.Array]:
        iteration, theta_ads, _, _ = carry
        next_theta, _ = model._newton_update(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )
        next_residual = model.surface_source_terms(
            next_theta,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        next_rho = _scaled_residual_rho(
            model,
            next_theta,
            next_residual,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )
        return iteration + 1, next_theta, next_residual, next_rho

    iteration, theta_star, final_residual, final_rho = jax.lax.while_loop(
        cond_fn, body_fn, (0, theta0, initial_residual, initial_rho)
    )
    residual_norm = jnp.linalg.norm(final_residual)
    converged = (
        (final_rho <= 1.0)
        & jnp.isfinite(residual_norm)
        & jnp.all(jnp.isfinite(theta_star))
    )
    return theta_star, iteration, converged, residual_norm, "newton"


def _x_to_theta(model: MicrokineticModel, x: jax.Array) -> jax.Array:
    """Unconstrained x -> per-site-group valid coverages via softmax transform."""
    return model._numbers_x_to_theta(x, mode="exponential")


def _theta_to_x(model: MicrokineticModel, theta: jax.Array) -> jax.Array:
    """Valid coverages -> unconstrained x (inverse of _x_to_theta)."""
    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float)
    theta_arr = jnp.asarray(theta, dtype=float)
    floor = max(float(jnp.finfo(theta_arr.dtype).tiny), 1.0e-30)
    if model._closed_site_conservation:
        return jnp.log(jnp.maximum(theta_arr, floor))
    n_groups = max(len(model._site_group_site_indices), 1)
    if n_groups == 1:
        vacant = jnp.maximum(1.0 - jnp.sum(theta_arr), floor)
    else:
        vacant = jnp.ones_like(theta_arr)
        for group_id in range(n_groups):
            mask = model._adsorbate_group_ids == group_id
            group_vacant = 1.0 - jnp.sum(jnp.where(mask, theta_arr, 0.0))
            vacant = jnp.where(mask, jnp.maximum(group_vacant, floor), vacant)
    return jnp.log(jnp.maximum(theta_arr, floor)) - jnp.log(vacant)


def _solve_log_space_steady_state(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 200,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, int, bool, float, str]:
    """Solve steady state in log-coverage space for numerical stability.

    The softmax reparametrisation keeps all variables O(1) and automatically
    satisfies theta_i > 0 and per-site-group sum(theta) < 1.  Newton iteration
    is performed in x-space with the Jacobian computed via ``jax.jacfwd``
    through the full chain ``stoich @ net_rates(theta(x))``.  The softmax
    bypass avoids the non-differentiable clipping in ``_project_adsorbates``.
    """

    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float), 0, True, 0.0, "log_newton"

    theta0 = model._project_adsorbates(model._coerce_adsorbate_coverages(initial_guess))
    if model._closed_site_conservation:
        theta0 = jnp.clip(theta0, 1e-20, 1.0)
        theta0 = theta0 / jnp.sum(theta0)
    else:
        theta0 = jnp.clip(theta0, 1e-20, 1.0 - 1e-10)
        n_groups = max(len(model._site_group_site_indices), 1)
        if n_groups == 1:
            total = jnp.sum(theta0)
            theta0 = jnp.where(total >= 1.0, theta0 * (1.0 - 1e-10) / total, theta0)
        else:
            for group_id in range(n_groups):
                mask = model._adsorbate_group_ids == group_id
                group_total = jnp.sum(jnp.where(mask, theta0, 0.0))
                theta0 = jnp.where(
                    mask & (group_total >= 1.0),
                    theta0 * (1.0 - 1e-10) / jnp.maximum(group_total, 1e-30),
                    theta0,
                )

    x = model._theta_to_x(theta0)

    resolved_temperature = model.temperature if temperature is None else temperature
    resolved_params = model._resolve_kinetic_parameters(
        parameters, resolved_temperature
    )
    gas_p = model._coerce_gas_partial_pressures(gas_partial_pressures)
    p_leaves, p_treedef = jax.tree_util.tree_flatten(resolved_params)
    log_cache = getattr(model, "_log_newton_jit_cache", None)
    if log_cache is None:
        log_cache = model._log_newton_jit_cache = BoundedIdentityCache(maxsize=64)
    l_key = (p_treedef, int(max_iterations), float(tolerance))
    jitted_log = log_cache.get(l_key)
    if jitted_log is None:
        stoich_ads = model.network.stoichiometric_matrix[
            jnp.asarray(model.adsorbate_indices), :
        ]
        n = model.n_adsorbates
        max_iters_arr = jnp.asarray(int(max_iterations), dtype=jnp.int32)
        scales = jnp.asarray([0.5**k for k in range(12)], dtype=float)

        @jax.jit
        def _run_log_newton(
            x_init: jax.Array,
            p_in: tuple[Any, ...],
            t_in: jax.Array,
            g_in: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            prms = jax.tree_util.tree_unflatten(p_treedef, p_in)

            def res_x(xv: jax.Array) -> jax.Array:
                th = model._x_to_theta(xv)
                rates = model.net_rates_array(
                    th, parameters=prms, temperature=t_in, gas_partial_pressures=g_in
                )
                return stoich_ads @ rates

            def rho_x(xv: jax.Array, r: jax.Array) -> jax.Array:
                return _scaled_residual_rho(
                    model,
                    model._x_to_theta(xv),
                    r,
                    parameters=prms,
                    temperature=t_in,
                    gas_partial_pressures=g_in,
                    tolerance=tolerance,
                )

            r0 = res_x(x_init)
            n0 = jnp.linalg.norm(r0)
            rho0 = rho_x(x_init, r0)
            alive0 = jnp.isfinite(n0) & (rho0 > 1.0)

            def _cond(carry: tuple[Any, ...]) -> jax.Array:
                it, _x, _rn, _rrho, alive = carry
                return cast(jax.Array, (it < max_iters_arr) & alive)

            def _body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                it, x_c, cur_norm, cur_rho, _ = carry
                r = res_x(x_c)
                J_x = jax.jacfwd(res_x)(x_c)
                if model._closed_site_conservation:
                    step = jnp.linalg.lstsq(J_x, -r, rcond=1.0e-12)[0]
                else:
                    d_scale = jnp.maximum(jnp.max(jnp.abs(J_x)), 1.0)
                    d_signs = jnp.where(jnp.diag(J_x) > 0.0, 1.0, -1.0)
                    reg = J_x + jnp.diag(d_signs * (1.0e-8 * d_scale))
                    if n == 1:
                        step = jnp.asarray([-r[0] / reg[0, 0]], dtype=float)
                    else:
                        step = jnp.linalg.solve(reg, -r)
                step = jnp.where(
                    jnp.all(jnp.isfinite(step)),
                    step,
                    -(model._numbers_pseudo_inverse(J_x) @ r),
                )
                step_ok = jnp.all(jnp.isfinite(step))
                step = jnp.where(step_ok, step, 0.0)
                sn = jnp.linalg.norm(step)
                step = jnp.where(
                    sn > 5.0, step * (5.0 / jnp.maximum(sn, 1.0e-30)), step
                )

                def _eval_scale(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                    xt = x_c + a * step
                    rt = res_x(xt)
                    tn = jnp.linalg.norm(rt)
                    trho = rho_x(xt, rt)
                    ok_t = (
                        jnp.all(jnp.isfinite(rt))
                        & jnp.all(jnp.isfinite(xt))
                        & _is_better_state(
                            trho, cur_rho, tn, cur_norm, tolerance=tolerance
                        )
                    )
                    return (
                        xt,
                        jnp.where(ok_t, trho, jnp.inf),
                        jnp.where(ok_t, tn, jnp.inf),
                    )

                x_trials, rho_trials, tn_trials = jax.vmap(_eval_scale)(scales)
                ok_mask = jnp.isfinite(rho_trials) & jnp.isfinite(tn_trials)
                first_ok = jnp.argmax(ok_mask)
                acc = step_ok & jnp.any(ok_mask)
                nx = jnp.where(acc, x_trials[first_ok], x_c)
                nn = jnp.where(acc, tn_trials[first_ok], cur_norm)
                nrho = jnp.where(acc, rho_trials[first_ok], cur_rho)
                keep = acc & (nrho > 1.0)
                return it + 1, nx, nn, nrho, keep

            iters, x_sol, r_norm_f, _, _ = jax.lax.while_loop(
                _cond,
                _body,
                (jnp.asarray(0, dtype=jnp.int32), x_init, n0, rho0, alive0),
            )
            th_sol = model._x_to_theta(x_sol)
            fin_res = res_x(x_sol)
            fin_norm = jnp.linalg.norm(fin_res)
            conv = rho_x(x_sol, fin_res) <= 1.0
            return th_sol, iters, conv & jnp.all(jnp.isfinite(th_sol)), fin_norm

        log_cache.set(l_key, _run_log_newton, tracked_objects=(model,))
        jitted_log = _run_log_newton

    theta_star, it_jax, conv_jax, norm_jax = jitted_log(
        x, tuple(p_leaves), jnp.asarray(resolved_temperature, dtype=float), gas_p
    )
    return theta_star, int(it_jax), bool(conv_jax), float(norm_jax), "log_newton"


def _numbers_theta_to_x(
    model: MicrokineticModel, theta_ads: jax.Array, *, mode: str
) -> jax.Array:
    """Invert the numbers parameterisation to build an initial ``x``.

    ``theta_ads`` (already floored/renormalised) is mapped back through the
    chosen parameterisation with the vacant-site number frozen (``1`` for
    ``squared`` — where it contributes ``1**2`` to the normalisation sum —
    and ``0`` for ``exponential`` — where it contributes ``e**0 = 1``).
    The vacancy per site group is kept strictly positive so ``x`` stays
    finite and the parameterisation never starts at its singular point.
    """

    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float)
    if model._closed_site_conservation:
        positive = jnp.maximum(theta_ads, _NUMBERS_INITIAL_THETA_FLOOR)
        return jnp.sqrt(positive) if mode == "squared" else jnp.log(positive)
    n_groups = max(len(model._site_group_site_indices), 1)
    if n_groups == 1:
        vacant = jnp.maximum(1.0 - jnp.sum(theta_ads), _NUMBERS_INITIAL_THETA_FLOOR)
    else:
        vacant = jnp.ones_like(theta_ads)
        for group_id in range(n_groups):
            mask = model._adsorbate_group_ids == group_id
            group_vacant = 1.0 - jnp.sum(jnp.where(mask, theta_ads, 0.0))
            vacant = jnp.where(
                mask, jnp.maximum(group_vacant, _NUMBERS_INITIAL_THETA_FLOOR), vacant
            )
    ratio = jnp.maximum(theta_ads, _NUMBERS_INITIAL_THETA_FLOOR) / vacant
    if mode == "squared":
        return jnp.sqrt(ratio)
    return jnp.log(ratio)


def _numbers_x_to_theta(
    model: MicrokineticModel, x: jax.Array, *, mode: str
) -> jax.Array:
    """Map numbers ``x`` to adsorbate coverages (CatMAP numbers converters).

    ``squared``: ``theta_i = x_i**2 / (1 + sum_{j in group(i)} x_j**2)`` —
    the vacant-site number is frozen at ``1``, mirroring CatMAP's
    ``SquaredNumbersToTheta``.  ``exponential``:
    ``theta_i = e**x_i / (1 + sum_{j in group(i)} e**x_j)`` with the
    vacant-site number frozen at ``0`` (``e**0 = 1``), mirroring CatMAP's
    ``ExponentialNumbersToTheta``.  In both cases coverages are strictly
    positive and per-site-group normalised (sum < 1), so no clamping or
    projection is needed anywhere in the numbers iteration.
    """

    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float)
    if model._closed_site_conservation:
        if mode == "squared":
            x_sq = x * x
            return x_sq / jnp.maximum(jnp.sum(x_sq), _NUMBERS_INITIAL_THETA_FLOOR)
        x_max = jnp.max(x)
        exp_x = jnp.exp(x - x_max)
        return exp_x / jnp.sum(exp_x)
    n_groups = max(len(model._site_group_site_indices), 1)
    if mode == "squared":
        x_sq = x * x
        if n_groups == 1:
            return x_sq / (1.0 + jnp.sum(x_sq))
        theta = jnp.zeros_like(x)
        for group_id in range(n_groups):
            mask = model._adsorbate_group_ids == group_id
            group_sum = jnp.sum(jnp.where(mask, x_sq, 0.0))
            theta = jnp.where(mask, x_sq / (1.0 + group_sum), theta)
        return theta
    theta = jnp.zeros_like(x)
    for group_id in range(n_groups):
        mask = model._adsorbate_group_ids == group_id
        x_group = jnp.where(mask, x, -jnp.inf)
        x_max = jnp.maximum(jnp.max(x_group), 0.0)
        exp_x = jnp.exp(x_group - x_max)
        denominator = jnp.exp(-x_max) + jnp.sum(exp_x)
        theta = jnp.where(mask, exp_x / denominator, theta)
    return theta


def _numbers_dtheta_dx(
    model: MicrokineticModel, x: jax.Array, *, mode: str
) -> jax.Array:
    """Analytic ``dtheta/dx`` conversion matrix for the numbers Jacobian.

    ``squared``: ``dtheta_i/dx_k = (2 x_i / S) delta_ik - 2 x_i**2 x_k / S**2``
    with ``S = 1 + sum_{j in group(i)} x_j**2`` (off-diagonal terms only
    within a site group).  Under ``_closed_site_conservation`` the map has
    no vacant-site ``+1`` (``theta = x**2 / max(sum x**2, floor)``, see
    ``_numbers_x_to_theta``), so the analytic Jacobian uses the same
    denominator ``S = max(sum x**2, floor)`` over all species.  The
    ``exponential`` branch (``theta_i delta_ik - theta_i theta_k`` within a
    site group) is exact for the closed softmax as well, because there the
    vacant-site number is frozen and its derivative vanishes.  These match
    the conversion matrices of CatMAP's ``SquaredNumbersToTheta`` and
    ``ExponentialNumbersToTheta`` (``get_conversion_matrix``).
    """

    n = model.n_adsorbates
    n_groups = max(len(model._site_group_site_indices), 1)
    same_group = (
        model._adsorbate_group_ids[:, None] == model._adsorbate_group_ids[None, :]
    )
    zero = jnp.zeros((n, n), dtype=float)
    if mode == "squared":
        x_sq = x * x
        if model._closed_site_conservation:
            group_sum = jnp.full(
                (n,),
                jnp.maximum(jnp.sum(x_sq), _NUMBERS_INITIAL_THETA_FLOOR),
                dtype=float,
            )
        elif n_groups == 1:
            group_sum = jnp.full((n,), 1.0 + jnp.sum(x_sq), dtype=float)
        else:
            group_sum = jnp.ones((n,), dtype=float)
            for group_id in range(n_groups):
                mask = model._adsorbate_group_ids == group_id
                group_total = 1.0 + jnp.sum(jnp.where(mask, x_sq, 0.0))
                group_sum = jnp.where(mask, group_total, group_sum)
        diagonal = 2.0 * x / group_sum
        row = 2.0 * x_sq / (group_sum**2)
        return jnp.diag(diagonal) - jnp.where(
            same_group, row[:, None] * x[None, :], zero
        )
    theta = model._numbers_x_to_theta(x, mode="exponential")
    return jnp.diag(theta) - jnp.where(
        same_group, theta[:, None] * theta[None, :], zero
    )


def _numbers_pseudo_inverse(
    model: MicrokineticModel,
    matrix: jax.Array,
    *,
    rcond: float = _NUMBERS_DEFAULT_RCOND,
) -> jax.Array:
    """Moore-Penrose pseudo-inverse via truncated SVD.

    Singular values below ``rcond * sigma_max`` are set to zero before
    inversion, producing the minimum-norm least-squares solution.  This is
    the float64 analogue of CatMAP's ``NewtonRootNumbers.moore_penrose_inverse``
    and keeps the Newton step finite when the numbers-space Jacobian is
    rank-deficient (e.g. a species whose coverage is exactly zero).
    """

    u, s, vt = jnp.linalg.svd(matrix, full_matrices=False)
    cutoff = rcond * jnp.max(s)
    s_inv = jnp.where(s > cutoff, 1.0 / s, 0.0)
    return (vt.T * s_inv) @ u.T


def _numbers_newton_update(
    model: MicrokineticModel,
    x: jax.Array,
    *,
    mode: str,
    parameters: ThermoKineticParameters | None,
    temperature: TemperatureLike | None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None,
    rcond: float = _NUMBERS_DEFAULT_RCOND,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, jax.Array]:
    """One numbers-space Newton step: ``x_{k+1} = x_k - pinv(J_x) F``.

    The residual ``F`` is the theta-space surface source term evaluated at
    ``theta(x)`` and ``J_x = J_theta @ dtheta/dx`` with the analytic
    conversion matrix.  Because the parameterisation keeps every coverage
    strictly inside the simplex, no clamping or projection is applied to
    the candidates; the line search halves the step until the residual
    stops decreasing (multi-candidate pattern shared with ``_newton_update``).
    """

    theta = model._numbers_x_to_theta(x, mode=mode)
    residual = model.surface_source_terms(
        theta,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    if model.n_adsorbates == 0:
        return x, residual
    jacobian_theta = jax.jacfwd(
        lambda state: model.surface_source_terms(
            state,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
    )(theta)
    jacobian_x = jacobian_theta @ model._numbers_dtheta_dx(x, mode=mode)
    step = -(model._numbers_pseudo_inverse(jacobian_x, rcond=rcond) @ residual)
    trial_scales = jnp.asarray([0.5**k for k in range(16)], dtype=float)
    candidates = jax.vmap(lambda scale: x + scale * step)(trial_scales)
    # Keep the vacant-site fraction representable in float64: without the
    # cap, a step can push ``sum x^2`` (or ``sum e^x``) past ~1e16 where
    # ``1 + sum`` rounds to ``sum`` and theta_free collapses to zero.
    if mode == "squared":
        norm_cap = _NUMBERS_X_NORM_CAP
        candidates = jax.vmap(
            lambda xv: xv
            * jnp.minimum(1.0, norm_cap / jnp.maximum(jnp.linalg.norm(xv), 1.0e-300))
        )(candidates)
    else:
        exp_cap = _NUMBERS_EXP_X_CAP
        candidates = jax.vmap(lambda xv: jnp.clip(xv, -exp_cap, exp_cap))(candidates)
    candidate_thetas = jax.vmap(lambda xv: model._numbers_x_to_theta(xv, mode=mode))(
        candidates
    )
    candidate_residuals = jax.vmap(
        lambda state: model.surface_source_terms(
            state,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
    )(candidate_thetas)
    scores = _candidate_scores(
        model,
        candidate_thetas,
        candidate_residuals,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        tolerance=tolerance,
    )
    best_index = jnp.argmin(scores)
    return candidates[best_index], candidate_residuals[best_index]


def _solve_numbers_steady_state(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    mode: str = "squared",
    rcond: float = _NUMBERS_DEFAULT_RCOND,
) -> tuple[jax.Array, int | jax.Array, bool | jax.Array, float | jax.Array, str]:
    """Solve the steady state in CatMAP numbers space.

    Aligns with CatMAP's ``SteadyStateNumbersSolver`` /
    ``NewtonRootNumbers``: the unknowns are the numbers ``x`` with the
    vacant-site numbers frozen (``fix_x_star`` semantics — one frozen
    vacant number per site group), coverages are recovered from
    ``theta = f(x)``, and the Newton step uses the Moore-Penrose
    pseudo-inverse of ``J_x = J_theta @ dtheta/dx`` so that rank-deficient
    (under-determined) Jacobians produce a least-squares minimum-norm step
    instead of a singular-matrix failure.

    Differences from CatMAP: CatMAP runs in mpmath arbitrary precision,
    while HetKin is float64.  The numbers parameterisation here addresses
    the *numerical ill-conditioning of strictly-zero coverages* (boundary
    fixed points, epsilon-floor artifacts, sub-normal underflow), not
    precision.  Convergence uses the scale-invariant residual ``rho``
    (``tolerance`` bounds each equation's net rate against its own gross
    flux) and ``max_iterations`` like the theta-space solvers; the
    returned theta is strictly positive and site-conserving by
    construction.
    """

    if model.n_adsorbates == 0:
        return jnp.zeros((0,), dtype=float), 0, True, 0.0, f"numbers_{mode}"
    theta0 = model._project_adsorbates(model._coerce_adsorbate_coverages(initial_guess))
    # Feasibilise the initial guess per site group (matching the log-space
    # solver): a single global rescaling would compress every site family of
    # a multi-site mechanism proportionally to the *total* occupancy instead
    # of only the families that violate their own site balance.
    if model._closed_site_conservation:
        theta0 = jnp.clip(theta0, 1e-20, 1.0)
        theta0 = theta0 / jnp.sum(theta0)
    else:
        theta0 = jnp.clip(theta0, 1e-20, 1.0 - 1e-10)
        n_groups = max(len(model._site_group_site_indices), 1)
        if n_groups == 1:
            total = jnp.sum(theta0)
            theta0 = jnp.where(total >= 1.0, theta0 * (1.0 - 1e-10) / total, theta0)
        else:
            for group_id in range(n_groups):
                mask = model._adsorbate_group_ids == group_id
                group_total = jnp.sum(jnp.where(mask, theta0, 0.0))
                theta0 = jnp.where(
                    mask & (group_total >= 1.0),
                    theta0 * (1.0 - 1e-10) / jnp.maximum(group_total, 1e-30),
                    theta0,
                )
    x = model._numbers_theta_to_x(theta0, mode=mode)
    is_traced = any(
        isinstance(leaf, jax.core.Tracer)
        for leaf in jax.tree_util.tree_leaves(
            (x, parameters, temperature, gas_partial_pressures)
        )
    )
    is_eager = not is_traced

    if is_eager:
        resolved_temperature = model.temperature if temperature is None else temperature
        resolved_parameters = model._resolve_kinetic_parameters(
            parameters, resolved_temperature
        )
        gas_pressures = model._coerce_gas_partial_pressures(gas_partial_pressures)
        p_leaves, p_treedef = jax.tree_util.tree_flatten(resolved_parameters)
        loop_cache = getattr(model, "_numbers_loop_jit_cache", None)
        if loop_cache is None:
            loop_cache = model._numbers_loop_jit_cache = BoundedIdentityCache(
                maxsize=64
            )
        nl_key = (p_treedef, mode, float(rcond), int(max_iterations), float(tolerance))
        jitted_numbers = loop_cache.get(nl_key)
        if jitted_numbers is None:
            max_iters_arr = jnp.asarray(int(max_iterations), dtype=jnp.int32)
            tol_arr = jnp.asarray(float(tolerance), dtype=float)
            stall_patience = jnp.asarray(_NEWTON_STALL_PATIENCE, dtype=jnp.int32)

            @jax.jit
            def _run_numbers_loop(
                x_init: jax.Array,
                p_in: tuple[Any, ...],
                t_in: jax.Array,
                g_in: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                prms = jax.tree_util.tree_unflatten(p_treedef, p_in)

                def rho_at_x(xv: jax.Array, r: jax.Array) -> jax.Array:
                    return _scaled_residual_rho(
                        model,
                        model._numbers_x_to_theta(xv, mode=mode),
                        r,
                        parameters=prms,
                        temperature=t_in,
                        gas_partial_pressures=g_in,
                        tolerance=tolerance,
                    )

                r0 = model.surface_source_terms(
                    model._numbers_x_to_theta(x_init, mode=mode),
                    parameters=prms,
                    temperature=t_in,
                    gas_partial_pressures=g_in,
                )
                n0 = jnp.linalg.norm(r0)
                rho0 = rho_at_x(x_init, r0)
                alive0 = jnp.isfinite(n0) & (rho0 > 1.0)

                def _cond(carry: tuple[Any, ...]) -> jax.Array:
                    it, _xc, _bx, _bn, _brho, _stall, alive = carry
                    return cast(jax.Array, (it < max_iters_arr) & alive)

                def _body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                    it, x_c, bx, bn, brho, stall, _alive = carry
                    nx, nr = model._numbers_newton_update(
                        x_c,
                        mode=mode,
                        parameters=prms,
                        temperature=t_in,
                        gas_partial_pressures=g_in,
                        rcond=rcond,
                        tolerance=tolerance,
                    )
                    nn = jnp.linalg.norm(nr)
                    n_rho = rho_at_x(nx, nr)
                    improved = _is_better_state(
                        n_rho, brho, nn, bn, tolerance=tolerance
                    )
                    nbx = jnp.where(improved, nx, bx)
                    nbn = jnp.where(improved, nn, bn)
                    nbrho = jnp.where(improved, n_rho, brho)
                    nb_stall = jnp.where(
                        ~improved, stall + 1, jnp.asarray(0, dtype=jnp.int32)
                    )
                    keep = (
                        jnp.isfinite(n_rho)
                        & (nbrho > 1.0)
                        & (nb_stall < stall_patience)
                    )
                    return it + 1, nx, nbx, nbn, nbrho, nb_stall, keep

                iters, _, best_x, best_norm, best_rho, _, _ = jax.lax.while_loop(
                    _cond,
                    _body,
                    (
                        jnp.asarray(0, dtype=jnp.int32),
                        x_init,
                        x_init,
                        n0,
                        rho0,
                        jnp.asarray(0, dtype=jnp.int32),
                        alive0,
                    ),
                )
                th_fin = model._numbers_x_to_theta(best_x, mode=mode)
                conv_rho = (best_rho <= 1.0) & jnp.all(jnp.isfinite(th_fin))
                conv_abs = (best_norm <= tol_arr) & jnp.all(jnp.isfinite(th_fin))
                return th_fin, iters, conv_rho, conv_abs, best_norm

            loop_cache.set(nl_key, _run_numbers_loop, tracked_objects=(model,))
            jitted_numbers = _run_numbers_loop

        temp_arr = jnp.asarray(resolved_temperature, dtype=float)
        th_star, it_jax, c_rho, c_abs, rn_jax = jitted_numbers(
            x, tuple(p_leaves), temp_arr, gas_pressures
        )
        iterations = int(it_jax)
        residual_norm = float(rn_jax)
        converged: bool | jax.Array = bool(c_rho)
        flux_scale_tier = (not bool(c_abs)) and converged
        # If direct numbers did not converge closely, seed via fast pure-JAX PTC and polish
        if not converged and residual_norm > 1.0e-6 and model.n_adsorbates:
            ptc_th, _, _, _ = model._run_jitted_ptc(
                theta0,
                parameters=resolved_parameters,
                temperature=resolved_temperature,
                gas_partial_pressures=gas_pressures,
                max_iterations=max(int(max_iterations), 120),
                tolerance=tolerance,
            )
            x_seeded = model._numbers_theta_to_x(
                jnp.clip(ptc_th, 1e-20, 1.0 - 1e-10), mode=mode
            )
            th2, it2, c_rho2, c_abs2, rn2 = jitted_numbers(
                x_seeded, tuple(p_leaves), temp_arr, gas_pressures
            )
            if float(rn2) < residual_norm:
                th_star = th2
                iterations += int(it2)
                residual_norm = float(rn2)
                converged = bool(c_rho2)
                flux_scale_tier = (not bool(c_abs2)) and converged
        return (
            th_star,
            iterations,
            converged,
            residual_norm,
            f"numbers_{mode}_flux_scale" if flux_scale_tier else f"numbers_{mode}",
        )

    residual = model.surface_source_terms(
        model._numbers_x_to_theta(x, mode=mode),
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    initial_rho = _scaled_residual_rho(
        model,
        model._numbers_x_to_theta(x, mode=mode),
        residual,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        tolerance=tolerance,
    )

    def cond_fn(carry: tuple[int, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        iteration, _, _, rho = carry
        return cast(jax.Array, (iteration < max_iterations) & (rho > 1.0))

    def body_fn(
        carry: tuple[int, jax.Array, jax.Array, jax.Array],
    ) -> tuple[int, jax.Array, jax.Array, jax.Array]:
        iteration, x_value, _, _ = carry
        next_x, next_residual = model._numbers_newton_update(
            x_value,
            mode=mode,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            rcond=rcond,
            tolerance=tolerance,
        )
        next_rho = _scaled_residual_rho(
            model,
            model._numbers_x_to_theta(next_x, mode=mode),
            next_residual,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )
        return iteration + 1, next_x, next_residual, next_rho

    iteration, x_star, final_residual, final_rho = jax.lax.while_loop(
        cond_fn, body_fn, (0, x, residual, initial_rho)
    )
    residual_norm = jnp.linalg.norm(final_residual)
    theta_star = model._numbers_x_to_theta(x_star, mode=mode)
    converged = (
        (final_rho <= 1.0)
        & jnp.isfinite(residual_norm)
        & jnp.all(jnp.isfinite(theta_star))
    )
    return (
        theta_star,
        iteration,
        converged,
        residual_norm,
        f"numbers_{mode}",
    )
