#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Descriptor-space 2D sweep engine for volcano plot generation.

The sweep maps a two-species (descriptor) energy grid onto steady-state
catalytic observables using the standard `schema → compile → run` pipeline.
Each grid point modifies the two descriptor species' formation energies in the
template ``ParameterSet`` and re-solves; transition-state energies are updated
automatically through ``TransitionStateScaling`` entries already present in the
template.

Serial execution propagates solutions across the grid, mirroring CatMAP's
``MinResidMapper``:

- Initial guesses are ranked by the residual norm they produce at the target
  point (smallest residual first), so the most local candidate is tried first.
- Coverage of every already-solved grid neighbour (up, left, up-left, up-right)
  is added to the candidate guess list, not just the previous point along y.
- When every candidate fails, the point is retried by bisecting the descriptor
  line toward the nearest solved point: the midpoint is solved first and its
  solution is used as the initial guess for the original point (at most
  ``_MAX_BISECTION_DEPTH`` halvings).

Parallelism uses ``multiprocessing.Pool`` to keep JAX re-tracing bounded and
to avoid GIL bottlenecks.  Parallel mode deliberately preserves the legacy
independent-point behaviour (no propagation).
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from dataclasses import dataclass
import logging
import math
import multiprocessing as mp
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.schema import (
    ParameterSet,
    ProblemDefinition,
    SpeciesThermo,
)
from hetkin.schema.validation import SchemaValidationError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Propagation / continuation controls
# ---------------------------------------------------------------------------

# Maximum number of midpoint solves when continuing a failed point toward the
# nearest solved point (CatMAP uses max_bisections for the same purpose).
_MAX_BISECTION_DEPTH = 2

# Neighbour directions already solved in serial scan order (x outer, y inner):
# up, left, up-left and up-right.  All four precede the current point in the
# serial traversal, so their solutions are always available when needed.
_SERIAL_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (-1, 0),
    (-1, -1),
    (-1, 1),
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DescriptorGrid:
    """2D grid over two descriptor (species formation energy) axes.

    Parameters
    ----------
    x_species:
        Name of the first descriptor species (x-axis binding energy).
    y_species:
        Name of the second descriptor species (y-axis binding energy).
    x_range:
        ``(E_min, E_max)`` for the x descriptor in eV.
    y_range:
        ``(E_min, E_max)`` for the y descriptor in eV.
    resolution:
        Number of points per axis, or ``(nx, ny)`` for non-square grids.
    """

    x_species: str
    y_species: str
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    resolution: int | tuple[int, int] = 30

    def nx_ny(self) -> tuple[int, int]:
        if isinstance(self.resolution, int):
            return self.resolution, self.resolution
        return int(self.resolution[0]), int(self.resolution[1])

    def x_values(self) -> np.ndarray:
        nx, _ = self.nx_ny()
        return np.linspace(self.x_range[0], self.x_range[1], nx)

    def y_values(self) -> np.ndarray:
        _, ny = self.nx_ny()
        return np.linspace(self.y_range[0], self.y_range[1], ny)


@dataclass(slots=True)
class SweepResult:
    """2D grid of catalytic observables over a descriptor space.

    All arrays have shape ``(nx, ny)`` matching ``grid.nx_ny()``.

    Attributes
    ----------
    grid:
        The descriptor grid that produced this result.
    descriptor_values:
        Array of shape ``(nx, ny, 2)`` holding ``(E_x, E_y)`` at each point.
    surface_coverages:
        Dict mapping adsorbate name → ``(nx, ny)`` steady-state coverage.
    net_rates:
        Dict mapping reaction label → ``(nx, ny)`` net rate (TOF units).
    turnover_frequencies:
        Dict mapping gas species name → ``(nx, ny)`` net production rate.
    converged:
        Boolean ``(nx, ny)`` array indicating Newton solver convergence.
    drc:
        Degree-of-rate-control arrays per elementary step.
        Dict ``reaction_label → (nx, ny)`` X_RC values. ``None`` unless
        ``compute_drc=True`` was passed to :meth:`DescriptorSweep.run`.
    failed_point_count:
        Number of grid points that failed to converge (or produced
        non-finite output).  ``0`` when every point succeeded.
    failure_reasons:
        Counts of the per-point errors recorded during the sweep, grouped by
        the first 80 characters of each error message.  Points that fail
        without raising an exception (plain non-convergence) are counted in
        ``failed_point_count`` but not listed here.
    """

    grid: DescriptorGrid
    descriptor_values: np.ndarray
    surface_coverages: dict[str, np.ndarray]
    net_rates: dict[str, np.ndarray]
    turnover_frequencies: dict[str, np.ndarray]
    converged: np.ndarray
    drc: dict[str, np.ndarray] | None = None
    failed_point_count: int = 0
    failure_reasons: dict[str, int] = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------
# Per-point worker (must be top-level for multiprocessing pickling)
# ---------------------------------------------------------------------------


def _solve_compiled_point(
    compiled: Any,
    *,
    initial_guess: dict[str, float] | None,
    compute_drc: bool,
    drc_target: str | None,
) -> dict[str, Any]:
    """Solve one compiled grid point with an explicit coverage guess.

    Returns a dict with keys:
        converged, coverages, net_rates, tof, drc (optional)

    ``compiled`` is the output of ``compile_meanfield_problem``; passing it in
    avoids re-compiling for every candidate initial guess of the same point.
    The Newton solver itself is untouched — only the initial guess differs
    between calls.
    """
    model = compiled.build_model()
    runtime_parameters = compiled.build_runtime_parameters()
    runtime_options = compiled.build_runtime_options()

    result = model.solve_steady_state(
        initial_guess=initial_guess or None,
        parameters=runtime_parameters,
        max_iterations=runtime_options.max_iterations,
        tolerance=runtime_options.tolerance,
    )

    # Compute gas-species TOF via gas_source_terms at steady state
    theta_ads = model._coerce_adsorbate_coverages(
        {k: v for k, v in result.coverages.items() if k != "*"}
    )
    tof_array = model.gas_source_terms(theta_ads, parameters=runtime_parameters)
    tof = {name: float(tof_array[i]) for i, name in enumerate(model.gas_species)}

    drc: dict[str, float] | None = None
    if compute_drc:
        try:
            from hetkin.analysis import degree_rate_control

            drc = degree_rate_control(
                model,
                parameters=runtime_parameters,
                target_reaction=drc_target,
            )
        except (ValueError, RuntimeError, TypeError, ArithmeticError, KeyError):
            drc = None

    out: dict[str, Any] = {
        "converged": result.converged,
        "coverages": dict(result.coverages),
        "net_rates": dict(result.net_rates),
        "tof": tof,
    }
    if compute_drc:
        out["drc"] = drc
    return out


def _run_one_point(
    args: tuple[ProblemDefinition, float, float, bool, str | None],
) -> dict[str, Any]:
    """Compile and solve one descriptor grid point.

    Returns a dict with keys:
        converged, coverages, net_rates, tof, drc (optional)
    """
    problem, ex, ey, compute_drc, drc_target = args
    from hetkin.compile.compiler import compile_meanfield_problem

    try:
        compiled = compile_meanfield_problem(problem)
        return _solve_compiled_point(
            compiled,
            initial_guess=compiled.initial_surface_coverages or None,
            compute_drc=compute_drc,
            drc_target=drc_target,
        )
    except (ValueError, RuntimeError, TypeError, ArithmeticError, KeyError) as exc:
        return {
            "converged": False,
            "coverages": {},
            "net_rates": {},
            "tof": {},
            "error": str(exc),
        }


def _run_one_point_with_initial_guess(
    *,
    problem: ProblemDefinition,
    initial_guess: dict[str, float] | None,
    compute_drc: bool,
    drc_target: str | None,
) -> dict[str, Any]:
    from hetkin.compile.compiler import compile_meanfield_problem

    try:
        compiled = compile_meanfield_problem(problem)
        return _solve_compiled_point(
            compiled,
            initial_guess=initial_guess,
            compute_drc=compute_drc,
            drc_target=drc_target,
        )
    except (ValueError, RuntimeError, TypeError, ArithmeticError, KeyError) as exc:
        return {
            "converged": False,
            "coverages": {},
            "net_rates": {},
            "tof": {},
            "error": str(exc),
        }


def _candidate_surface_guesses(
    *,
    compiled: Any,
    propagated_coverages: dict[str, float] | None,
    neighbor_guesses: tuple[tuple[str, dict[str, float]], ...] = (),
    extrapolated_guesses: tuple[tuple[str, dict[str, float]], ...] = (),
) -> tuple[
    tuple[tuple[str, dict[str, float] | None], ...],
    tuple[tuple[str, dict[str, float] | None], ...],
]:
    """Build candidate initial-coverage guesses for one point.

    Returns two groups as ``(propagation, fallback)``:

    - ``propagation``: coverages carried from already-solved points — the
      previous point along y (legacy), each solved grid neighbour and any
      extrapolated guesses.  These are always tried before the fallbacks.
    - ``fallback``: the legacy heuristic guesses (compile default, empty,
      balanced, single-species), kept in their original relative order.

    Duplicate guesses (by adsorbate coverage vector) are dropped.  The caller
    ranks each group by residual before attempting solves.
    """
    model = compiled.build_model()
    adsorbate_names = tuple(model.network.species_names[idx] for idx in model.adsorbate_indices)
    compile_default = dict(compiled.initial_surface_coverages)
    empty_surface = {name: 0.0 for name in adsorbate_names}
    balanced_surface = (
        {name: 1.0 / len(adsorbate_names) for name in adsorbate_names} if adsorbate_names else {}
    )
    seen: set[tuple[tuple[str, float], ...] | None] = set()

    def add_candidate(
        candidates: list[tuple[str, dict[str, float] | None]],
        label: str,
        guess: dict[str, float] | None,
    ) -> None:
        normalized = (
            None
            if guess is None
            else tuple((name, float(guess.get(name, 0.0))) for name in sorted(adsorbate_names))
        )
        if normalized in seen:
            return
        seen.add(normalized)
        candidates.append((label, None if guess is None else dict(guess)))

    propagation: list[tuple[str, dict[str, float] | None]] = []
    add_candidate(propagation, "propagated", propagated_coverages)
    for label, guess in neighbor_guesses:
        add_candidate(propagation, label, guess)
    for label, guess in extrapolated_guesses:
        add_candidate(propagation, label, guess)

    fallback: list[tuple[str, dict[str, float] | None]] = []
    add_candidate(fallback, "compile_default", compile_default)
    add_candidate(fallback, "empty_surface", empty_surface)
    add_candidate(fallback, "balanced_surface", balanced_surface)
    for adsorbate_name in adsorbate_names:
        add_candidate(
            fallback,
            f"single_{adsorbate_name}",
            {name: 1.0 if name == adsorbate_name else 0.0 for name in adsorbate_names},
        )
    return tuple(propagation), tuple(fallback)


def _candidate_residual(
    model: Any,
    runtime_parameters: Any,
    guess: dict[str, float] | None,
) -> float:
    """Residual norm of a coverage guess at the current point.

    Mirrors CatMAP's min-residual idea: the steady-state residual produced by
    a candidate guess measures how close that guess is to the local solution,
    so candidates with the smallest residual are the most promising initial
    guesses.  Guesses that cannot be evaluated get an infinite residual and
    are tried last.
    """
    if guess is None:
        return math.inf
    try:
        theta_ads = model._coerce_adsorbate_coverages(guess)
        residual = model.surface_source_terms(theta_ads, parameters=runtime_parameters)
        norm = float(jnp.linalg.norm(residual))
        return norm if math.isfinite(norm) else math.inf
    except (ValueError, RuntimeError, TypeError, ArithmeticError, KeyError):
        return math.inf


def _rank_candidates_by_residual(
    model: Any,
    runtime_parameters: Any,
    candidates: tuple[tuple[str, dict[str, float] | None], ...],
) -> list[tuple[str, dict[str, float] | None]]:
    """Order a candidate group by ascending residual norm (stable)."""
    scored = [
        (_candidate_residual(model, runtime_parameters, guess), order, (label, guess))
        for order, (label, guess) in enumerate(candidates)
    ]
    scored.sort(key=lambda entry: (entry[0], entry[1]))
    return [item for _, _, item in scored]


def _result_is_finite(result: dict[str, Any]) -> bool:
    for value in result.get("coverages", {}).values():
        if not math.isfinite(float(value)):
            return False
    for value in result.get("net_rates", {}).values():
        if not math.isfinite(float(value)):
            return False
    return all(math.isfinite(float(value)) for value in result.get("tof", {}).values())


# Errors recorded on per-point results are grouped by this many leading
# characters so that identical messages raised at different grid points land
# in the same ``SweepResult.failure_reasons`` bucket.
_FAILURE_REASON_PREFIX_LENGTH = 80


def _summarize_failures(results: list[dict[str, Any]]) -> tuple[int, dict[str, int]]:
    """Count failed sweep points and classify the errors they recorded.

    A point is failed when it did not converge or produced non-finite output
    (the same criterion ``DescriptorSweep.run`` uses to decide whether to
    retry a point).  Errors stored under the per-point ``"error"`` key are
    grouped by their first ``_FAILURE_REASON_PREFIX_LENGTH`` characters, so
    every grid point contributes one count to its bucket.

    Returns ``(failed_point_count, failure_reasons)``.
    """
    failed_count = 0
    reasons: dict[str, int] = {}
    for result in results:
        if bool(result.get("converged", False)) and _result_is_finite(result):
            continue
        failed_count += 1
        error = result.get("error")
        if not error:
            continue
        reason = str(error)[:_FAILURE_REASON_PREFIX_LENGTH]
        reasons[reason] = reasons.get(reason, 0) + 1
    return failed_count, reasons


def _run_point_with_fallback(
    *,
    problem: ProblemDefinition,
    propagated_coverages: dict[str, float] | None,
    compute_drc: bool,
    drc_target: str | None,
    neighbor_guesses: tuple[tuple[str, dict[str, float]], ...] = (),
    extrapolated_guesses: tuple[tuple[str, dict[str, float]], ...] = (),
) -> dict[str, Any]:
    """Solve one point, trying candidate initial guesses until one converges.

    Candidates are assembled by :func:`_candidate_surface_guesses` into two
    groups — propagation guesses (previous point, solved neighbours,
    extrapolations) and legacy fallbacks.  Each group is ranked by the
    residual norm its guess produces at this point (smallest first), and the
    groups are tried in order; the first converged finite result wins.
    """
    from hetkin.compile.compiler import compile_meanfield_problem

    try:
        compiled = compile_meanfield_problem(problem)
        model = compiled.build_model()
        runtime_parameters = compiled.build_runtime_parameters()
    except (ValueError, RuntimeError, TypeError, ArithmeticError, KeyError) as exc:
        return {
            "converged": False,
            "coverages": {},
            "net_rates": {},
            "tof": {},
            "error": str(exc),
            "attempts": (),
        }

    propagation, fallback = _candidate_surface_guesses(
        compiled=compiled,
        propagated_coverages=propagated_coverages,
        neighbor_guesses=neighbor_guesses,
        extrapolated_guesses=extrapolated_guesses,
    )
    ranked = _rank_candidates_by_residual(model, runtime_parameters, propagation)
    ranked += _rank_candidates_by_residual(model, runtime_parameters, fallback)

    attempts: list[tuple[str, dict[str, Any]]] = []
    for label, guess in ranked:
        try:
            result = _solve_compiled_point(
                compiled=compiled,
                initial_guess=guess,
                compute_drc=compute_drc,
                drc_target=drc_target,
            )
        except (ValueError, RuntimeError, TypeError, ArithmeticError, KeyError) as exc:
            result = {
                "converged": False,
                "coverages": {},
                "net_rates": {},
                "tof": {},
                "error": str(exc),
            }
        attempts.append((label, result))
        if bool(result.get("converged", False)) and _result_is_finite(result):
            output = dict(result)
            output["attempts"] = tuple(name for name, _ in attempts)
            return output
    finite_attempts = [(label, result) for label, result in attempts if _result_is_finite(result)]
    pool = finite_attempts if finite_attempts else attempts
    best_label, best_result = max(
        pool,
        key=lambda item: (
            1 if bool(item[1].get("converged", False)) else 0,
            len(item[1].get("coverages", {})),
            len(item[1].get("net_rates", {})),
        ),
    )
    del best_label
    output = dict(best_result)
    output["attempts"] = tuple(name for name, _ in attempts)
    return output


def _patch_species_energies(
    parameter_set: ParameterSet,
    overrides: dict[str, float],
) -> ParameterSet:
    """Return a new ParameterSet with updated formation_energy_ev values."""
    new_thermo: list[SpeciesThermo] = []
    for item in parameter_set.species_thermo:
        if item.species in overrides:
            new_thermo.append(
                dataclasses.replace(item, formation_energy_ev=overrides[item.species])
            )
        else:
            new_thermo.append(item)
    return dataclasses.replace(parameter_set, species_thermo=tuple(new_thermo))


# ---------------------------------------------------------------------------
# Multi-direction propagation and bisection continuation
# ---------------------------------------------------------------------------


def _collect_solved_neighbor_guesses(
    solved_points: dict[tuple[int, int], dict[str, float]],
    i: int,
    j: int,
) -> tuple[tuple[str, dict[str, float]], ...]:
    """Collect coverages of all already-solved grid neighbours of (i, j).

    Uses the ``_SERIAL_NEIGHBOR_OFFSETS`` directions (up, left, up-left,
    up-right), all of which precede (i, j) in serial scan order.  Each solved
    neighbour contributes its steady-state coverages as one candidate guess.
    """
    guesses: list[tuple[str, dict[str, float]]] = []
    for di, dj in _SERIAL_NEIGHBOR_OFFSETS:
        key = (i + di, j + dj)
        coverages = solved_points.get(key)
        if coverages is not None:
            guesses.append((f"neighbor_{key[0]},{key[1]}", dict(coverages)))
    return tuple(guesses)


def _extrapolated_guess(
    solved_points: dict[tuple[int, int], dict[str, float]],
    i: int,
    j: int,
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> tuple[tuple[str, dict[str, float]], ...]:
    """Linearly extrapolate a coverage guess from two solved neighbours.

    Mirrors CatMAP's ``extrapolate_coverages``: the coverage change between
    two solved points is scaled by the projection of the target point onto
    their connecting line and added to the first point's coverages.  Only the
    first usable pair in a fixed priority order is used, so the result is
    deterministic; the residual ranking of candidates decides whether the
    extrapolated guess is actually useful.
    """
    px = float(x_values[i])
    py = float(y_values[j])
    pair_keys: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
        ((i - 1, j), (i, j - 1)),
        ((i - 1, j), (i - 1, j - 1)),
        ((i, j - 1), (i - 1, j - 1)),
        ((i - 1, j), (i - 1, j + 1)),
    )
    for a_key, b_key in pair_keys:
        a_coverages = solved_points.get(a_key)
        b_coverages = solved_points.get(b_key)
        if a_coverages is None or b_coverages is None:
            continue
        ax = float(x_values[a_key[0]])
        ay = float(y_values[a_key[1]])
        bx = float(x_values[b_key[0]])
        by = float(y_values[b_key[1]])
        dx = bx - ax
        dy = by - ay
        denominator = dx * dx + dy * dy
        if denominator <= 0.0:
            continue
        t = ((px - ax) * dx + (py - ay) * dy) / denominator
        t = min(max(t, -1.0), 2.0)
        guess = {
            name: min(
                max(
                    float(a_coverages[name])
                    + t * (float(b_coverages[name]) - float(a_coverages[name])),
                    0.0,
                ),
                1.0,
            )
            for name in a_coverages
        }
        label = f"extrapolated_{a_key[0]},{a_key[1]}_{b_key[0]},{b_key[1]}"
        return ((label, guess),)
    return ()


def _run_point_with_bisection(
    *,
    failed_result: dict[str, Any],
    problem: ProblemDefinition,
    problem_factory: Callable[[float, float], ProblemDefinition],
    solved_points: dict[tuple[int, int], dict[str, float]],
    i: int,
    j: int,
    x_values: np.ndarray,
    y_values: np.ndarray,
    compute_drc: bool,
    drc_target: str | None,
) -> dict[str, Any]:
    """Retry a failed point by bisecting toward the nearest solved point.

    CatMAP's ``bisect_descriptor_line`` advances from a known-good point to a
    failing point by halving the descriptor distance on every failure.  This
    simpler variant solves the midpoint of the line between the failing point
    and the nearest solved point, then uses the midpoint solution as an
    initial guess for the failing point — reusing the regular
    :func:`_run_point_with_fallback` pipeline at every step.  At most
    ``_MAX_BISECTION_DEPTH`` halvings are attempted; if none helps, the
    original failed result is returned unchanged.
    """
    if not solved_points:
        return failed_result
    px = float(x_values[i])
    py = float(y_values[j])
    nearest_key = min(
        solved_points,
        key=lambda key: ((float(x_values[key[0]]) - px) ** 2 + (float(y_values[key[1]]) - py) ** 2),
    )
    anchor_x = float(x_values[nearest_key[0]])
    anchor_y = float(y_values[nearest_key[1]])
    anchor_coverages = dict(solved_points[nearest_key])

    for _ in range(_MAX_BISECTION_DEPTH):
        mid_x = 0.5 * (px + anchor_x)
        mid_y = 0.5 * (py + anchor_y)
        if (mid_x, mid_y) == (px, py):
            break
        mid_result = _run_point_with_fallback(
            problem=problem_factory(mid_x, mid_y),
            propagated_coverages=anchor_coverages,
            compute_drc=compute_drc,
            drc_target=drc_target,
        )
        if not (
            bool(mid_result.get("converged", False))
            and mid_result.get("coverages")
            and _result_is_finite(mid_result)
        ):
            break
        anchor_coverages = dict(mid_result["coverages"])
        anchor_x, anchor_y = mid_x, mid_y
        retry = _run_point_with_fallback(
            problem=problem,
            propagated_coverages=anchor_coverages,
            compute_drc=compute_drc,
            drc_target=drc_target,
        )
        if bool(retry.get("converged", False)) and _result_is_finite(retry):
            return retry
    return failed_result


# ---------------------------------------------------------------------------
# Main sweep class
# ---------------------------------------------------------------------------


class DescriptorSweep:
    """Vectorized 2D descriptor-space sweep for volcano plots.

    Parameters
    ----------
    template:
        A fully specified ``ProblemDefinition`` that will be cloned at each
        grid point.  Must be a mean-field problem.  Its ``ParameterSet``
        must include ``SpeciesThermo`` entries for both descriptor species.
    grid:
        Descriptor axes and resolution.
    """

    def __init__(
        self,
        *,
        template: ProblemDefinition,
        grid: DescriptorGrid,
    ) -> None:
        self.template = template
        self.grid = grid
        self._validate()

    def _validate(self) -> None:
        from hetkin.schema import SolverFamily

        if self.template.solver.family is not SolverFamily.MEANFIELD:
            raise SchemaValidationError("DescriptorSweep requires a mean-field template problem")
        species_names = {item.species for item in self.template.thermo.species_thermo}
        for spec in (self.grid.x_species, self.grid.y_species):
            if spec not in species_names:
                raise SchemaValidationError(
                    f"descriptor species {spec!r} not found in template ParameterSet.species_thermo"
                )

    def _problem_at_point(self, ex: float, ey: float) -> ProblemDefinition:
        """Return a clone of the template with descriptor energies overridden."""
        new_thermo = _patch_species_energies(
            self.template.thermo,
            {self.grid.x_species: ex, self.grid.y_species: ey},
        )
        return dataclasses.replace(self.template, thermo=new_thermo)

    def run(
        self,
        *,
        compute_drc: bool = False,
        drc_target_reaction: str | None = None,
        n_jobs: int = 1,
    ) -> SweepResult:
        """Run the 2D descriptor sweep.

        Parameters
        ----------
        compute_drc:
            If ``True``, compute degree-of-rate-control (DRC) at each grid
            point and store in ``SweepResult.drc`` as
            ``reaction_label → (nx, ny)`` arrays.
        drc_target_reaction:
            Which elementary step's net rate is used as the DRC target.
            ``None`` means the default target used by
            :func:`~hetkin.analysis.degree_rate_control` (the sum of all
            surface rates).
        n_jobs:
            Number of parallel worker processes.  Use ``1`` for serial
            execution (recommended for debugging).  Values > 1 use
            ``multiprocessing.Pool``.

        Notes
        -----
        Serial execution (``n_jobs == 1``) propagates solutions between
        adjacent grid points: every already-solved neighbour's coverages are
        candidate initial guesses (ranked by residual), and failed points are
        retried by bisecting toward the nearest solved point.  Parallel
        execution keeps the legacy independent-point behaviour.
        """
        nx, ny = self.grid.nx_ny()
        x_vals = self.grid.x_values()
        y_vals = self.grid.y_values()

        if n_jobs == 1:
            return self._run_vectorized_with_fallback(
                nx=nx,
                ny=ny,
                x_vals=x_vals,
                y_vals=y_vals,
                compute_drc=compute_drc,
                drc_target_reaction=drc_target_reaction,
            )
        else:
            # Parallel mode preserves the legacy independent-point behavior.
            tasks = []
            for ex in x_vals:
                for ey in y_vals:
                    tasks.append(
                        (
                            self._problem_at_point(float(ex), float(ey)),
                            float(ex),
                            float(ey),
                            compute_drc,
                            drc_target_reaction,
                        )
                    )
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_jobs) as pool:
                results_flat = pool.map(_run_one_point, tasks)

        # Collect output names from first converged result
        sample = next((r for r in results_flat if r["converged"]), results_flat[0])
        coverage_keys = list(sample.get("coverages", {}).keys())
        rate_keys = list(sample.get("net_rates", {}).keys())
        tof_keys = list(sample.get("tof", {}).keys())

        # Allocate output arrays
        descriptor_values = np.zeros((nx, ny, 2), dtype=float)
        converged = np.zeros((nx, ny), dtype=bool)
        coverages_arr: dict[str, np.ndarray] = {k: np.full((nx, ny), np.nan) for k in coverage_keys}
        rates_arr: dict[str, np.ndarray] = {k: np.full((nx, ny), np.nan) for k in rate_keys}
        tof_arr: dict[str, np.ndarray] = {k: np.full((nx, ny), np.nan) for k in tof_keys}

        # DRC arrays: reaction_label → (nx, ny)
        drc_arr: dict[str, np.ndarray] | None = None
        if compute_drc:
            drc_sample = next(
                (r.get("drc") for r in results_flat if r.get("converged") and r.get("drc")),
                None,
            )
            if drc_sample:
                drc_arr = {step: np.full((nx, ny), np.nan) for step in drc_sample}

        for task_idx, (res, (_, ex, ey, _cd, _dt)) in enumerate(
            zip(results_flat, tasks, strict=True)
        ):
            i = task_idx // ny
            j = task_idx % ny
            descriptor_values[i, j, 0] = ex
            descriptor_values[i, j, 1] = ey
            converged[i, j] = bool(res.get("converged", False))
            for k in coverage_keys:
                coverages_arr[k][i, j] = res.get("coverages", {}).get(k, np.nan)
            for k in rate_keys:
                rates_arr[k][i, j] = res.get("net_rates", {}).get(k, np.nan)
            for k in tof_keys:
                tof_arr[k][i, j] = res.get("tof", {}).get(k, np.nan)
            if drc_arr is not None:
                point_drc = res.get("drc") or {}
                for step, arr in drc_arr.items():
                    val = point_drc.get(step)
                    arr[i, j] = float(val) if val is not None else np.nan

        failed_point_count, failure_reasons = _summarize_failures(results_flat)
        if failed_point_count:
            warnings.warn(
                f"{failed_point_count} of {len(results_flat)} sweep points failed "
                "to converge; see failure_reasons",
                stacklevel=2,
            )

        return SweepResult(
            grid=self.grid,
            descriptor_values=descriptor_values,
            surface_coverages=coverages_arr,
            net_rates=rates_arr,
            turnover_frequencies=tof_arr,
            converged=converged,
            drc=drc_arr,
            failed_point_count=failed_point_count,
            failure_reasons=failure_reasons,
        )

    def _run_vectorized_simple_electrochemical_fallback(
        self,
        *,
        nx: int,
        ny: int,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        compute_drc: bool,
        drc_target_reaction: str | None,
    ) -> SweepResult:
        """Delegate CatMAP simple-electrochemical TS sweeps to the scalar point path."""
        tasks = [
            (
                self._problem_at_point(float(ex), float(ey)),
                float(ex),
                float(ey),
                compute_drc,
                drc_target_reaction,
            )
            for ex in x_vals
            for ey in y_vals
        ]
        results_flat = [_run_one_point(task) for task in tasks]
        sample = next((r for r in results_flat if r["converged"]), results_flat[0])
        coverage_keys = list(sample.get("coverages", {}).keys())
        rate_keys = list(sample.get("net_rates", {}).keys())
        tof_keys = list(sample.get("tof", {}).keys())
        descriptor_values = np.zeros((nx, ny, 2), dtype=float)
        converged = np.zeros((nx, ny), dtype=bool)
        coverages_arr = {k: np.full((nx, ny), np.nan) for k in coverage_keys}
        rates_arr = {k: np.full((nx, ny), np.nan) for k in rate_keys}
        tof_arr = {k: np.full((nx, ny), np.nan) for k in tof_keys}
        drc_arr = None
        if compute_drc:
            drc_sample = next(
                (r.get("drc") for r in results_flat if r.get("converged") and r.get("drc")),
                None,
            )
            if drc_sample:
                drc_arr = {step: np.full((nx, ny), np.nan) for step in drc_sample}
        for task_idx, (res, (_, ex, ey, _cd, _dt)) in enumerate(
            zip(results_flat, tasks, strict=True)
        ):
            ii, jj = divmod(task_idx, ny)
            descriptor_values[ii, jj, 0] = ex
            descriptor_values[ii, jj, 1] = ey
            converged[ii, jj] = bool(res.get("converged", False))
            for k in coverage_keys:
                coverages_arr[k][ii, jj] = res.get("coverages", {}).get(k, np.nan)
            for k in rate_keys:
                rates_arr[k][ii, jj] = res.get("net_rates", {}).get(k, np.nan)
            for k in tof_keys:
                tof_arr[k][ii, jj] = res.get("tof", {}).get(k, np.nan)
            if drc_arr is not None:
                pt_drc = res.get("drc") or {}
                for step, arr in drc_arr.items():
                    val = pt_drc.get(step)
                    arr[ii, jj] = float(val) if val is not None else np.nan
        failed_point_count, failure_reasons = _summarize_failures(results_flat)
        return SweepResult(
            grid=self.grid,
            descriptor_values=descriptor_values,
            surface_coverages=coverages_arr,
            net_rates=rates_arr,
            turnover_frequencies=tof_arr,
            converged=converged,
            drc=drc_arr,
            failed_point_count=failed_point_count,
            failure_reasons=failure_reasons,
        )

    def _prepare_vectorized_grid_parameters(
        self,
        *,
        model: Any,
        runtime_base: Any,
        species_names: tuple[str, ...],
        x_idx: int,
        y_idx: int,
        ex0: float,
        ey0: float,
        ex_grid: np.ndarray,
        ey_grid: np.ndarray,
    ) -> tuple[Any, Any]:
        total_points = int(ex_grid.size)
        dx_flat = jnp.asarray(ex_grid.ravel() - ex0, dtype=float)
        dy_flat = jnp.asarray(ey_grid.ravel() - ey0, dtype=float)

        raw_base = dataclasses.replace(
            model.parameters,
            base_activation_energy=runtime_base.base_activation_energy,
            reverse_activation_energy=runtime_base.reverse_activation_energy,
            prefactor_log=runtime_base.prefactor_log,
            reverse_prefactor_log=runtime_base.reverse_prefactor_log,
        )
        raw_species = jnp.broadcast_to(
            raw_base.species_energies[None, :], (total_points, len(species_names))
        )
        raw_species = raw_species.at[:, x_idx].add(dx_flat)
        raw_species = raw_species.at[:, y_idx].add(dy_flat)

        def _tile_to_batch(leaf: Any) -> Any:
            if leaf is None:
                return None
            if isinstance(leaf, jax.Array) or hasattr(leaf, "shape"):
                return jnp.broadcast_to(leaf[None, ...], (total_points,) + tuple(leaf.shape))
            return jnp.full((total_points,), float(leaf), dtype=float)

        batched_raw = dataclasses.replace(
            jax.tree.map(_tile_to_batch, raw_base), species_energies=raw_species
        )
        eff_species = jnp.broadcast_to(
            runtime_base.species_energies[None, :], (total_points, len(species_names))
        )
        eff_species = eff_species.at[:, x_idx].add(dx_flat)
        eff_species = eff_species.at[:, y_idx].add(dy_flat)
        batched_runtime = dataclasses.replace(
            jax.tree.map(_tile_to_batch, runtime_base), species_energies=eff_species
        )
        return batched_raw, batched_runtime

    def _recover_vectorized_grid_misses(
        self,
        *,
        model: Any,
        base_compiled: Any,
        runtime_base: Any,
        runtime_options: Any,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        x_idx: int,
        y_idx: int,
        ex0: float,
        ey0: float,
        adsorbate_names: tuple[str, ...],
        thetas_arr: np.ndarray,
        conv_arr: np.ndarray,
    ) -> dict[str, int]:
        ny = len(y_vals)
        total_points = len(x_vals) * ny

        def _runtime_at(ex_val: float, ey_val: float) -> Any:
            sp = runtime_base.species_energies
            sp = sp.at[x_idx].add(float(ex_val) - ex0)
            sp = sp.at[y_idx].add(float(ey_val) - ey0)
            return dataclasses.replace(runtime_base, species_energies=sp)

        solved_points: dict[tuple[int, int], dict[str, float]] = {}
        for flat_idx in range(total_points):
            if not conv_arr[flat_idx]:
                continue
            ii, jj = divmod(flat_idx, ny)
            solved_points[(ii, jj)] = {
                name: float(thetas_arr[flat_idx, k]) for k, name in enumerate(adsorbate_names)
            }

        all_neighbor_offsets = (
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        )
        legacy_guesses = (
            base_compiled.initial_surface_coverages or None,
            None,
            {name: 0.0 for name in adsorbate_names},
        )
        failure_reasons: dict[str, int] = {}

        def _solve_scalar_at(
            ex_val: float,
            ey_val: float,
            candidates: list[dict[str, float] | None],
        ) -> tuple[bool, np.ndarray]:
            rt_params = _runtime_at(ex_val, ey_val)
            ranked: list[tuple[float, int, dict[str, float] | None]] = []
            for order, guess in enumerate(candidates):
                try:
                    t_guess = model._coerce_adsorbate_coverages(guess)
                    norm = float(
                        jnp.linalg.norm(model.surface_source_terms(t_guess, parameters=rt_params))
                    )
                    score = norm if math.isfinite(norm) else math.inf
                except (ValueError, RuntimeError, TypeError, ArithmeticError):
                    score = math.inf
                ranked.append((score, order, guess))
            ranked.sort(key=lambda item: (item[0], item[1]))
            best_theta = thetas_arr[0] if total_points else np.zeros((model.n_adsorbates,))
            have_finite = False
            for _, _, guess in ranked:
                try:
                    t_sol, status = model.solve_steady_state_coverages_with_status(
                        initial_guess=guess,
                        parameters=rt_params,
                        max_iterations=runtime_options.max_iterations,
                        tolerance=runtime_options.tolerance,
                    )
                    t_np = np.asarray(t_sol, dtype=float)
                    if bool(np.all(np.isfinite(t_np))):
                        best_theta = t_np
                        have_finite = True
                        if status.converged:
                            return True, t_np
                except (ValueError, RuntimeError, TypeError, ArithmeticError) as exc:
                    msg = str(exc)[:_FAILURE_REASON_PREFIX_LENGTH]
                    if msg:
                        failure_reasons[msg] = failure_reasons.get(msg, 0) + 1
            return False, best_theta if have_finite else np.full((model.n_adsorbates,), np.nan)

        for flat_idx in range(total_points):
            if conv_arr[flat_idx]:
                continue
            ii, jj = divmod(flat_idx, ny)
            px = float(x_vals[ii])
            py = float(y_vals[jj])
            candidates: list[dict[str, float] | None] = []
            for di, dj in all_neighbor_offsets:
                cov = solved_points.get((ii + di, jj + dj))
                if cov is not None:
                    candidates.append(cov)
            candidates.extend(
                _extrapolate_pair
                for _, _extrapolate_pair in _extrapolated_guess(
                    solved_points, ii, jj, x_vals, y_vals
                )
            )
            candidates.extend(legacy_guesses)
            ok, t_sol_np = _solve_scalar_at(px, py, candidates)
            if not ok and solved_points:
                nearest_key = min(
                    solved_points,
                    key=lambda key: (
                        (float(x_vals[key[0]]) - px) ** 2 + (float(y_vals[key[1]]) - py) ** 2
                    ),
                )
                ax = float(x_vals[nearest_key[0]])
                ay = float(y_vals[nearest_key[1]])
                anchor_cov: dict[str, float] | None = solved_points[nearest_key]
                for _depth in range(_MAX_BISECTION_DEPTH):
                    mx = 0.5 * (px + ax)
                    my = 0.5 * (py + ay)
                    if (mx, my) == (px, py):
                        break
                    m_ok, m_theta = _solve_scalar_at(mx, my, [anchor_cov])
                    if not m_ok or not np.all(np.isfinite(m_theta)):
                        break
                    anchor_cov = {name: float(m_theta[k]) for k, name in enumerate(adsorbate_names)}
                    ax, ay = mx, my
                    ok, t_sol_np = _solve_scalar_at(px, py, [anchor_cov])
                    if ok:
                        break
            conv_arr[flat_idx] = ok
            thetas_arr[flat_idx] = t_sol_np
            if ok and np.all(np.isfinite(t_sol_np)):
                solved_points[(ii, jj)] = {
                    name: float(t_sol_np[k]) for k, name in enumerate(adsorbate_names)
                }

        return failure_reasons

    def _run_vectorized_with_fallback(
        self,
        *,
        nx: int,
        ny: int,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        compute_drc: bool,
        drc_target_reaction: str | None,
    ) -> SweepResult:
        """Compile template once, batch-solve grid via vmap, and fall back only on misses."""
        from hetkin.analysis import degree_rate_control, degree_rate_control_batch
        from hetkin.compile.compiler import (
            _catmap_simple_transition_state_species,
            _electrochem_by_reaction,
            _uses_catmap_simple_electrochemical,
            compile_meanfield_problem,
        )

        # CatMAP simple-electrochemical TS species adjust base_activation_energy at compile
        # time; delegate that uncommon case directly to the per-point pipeline.
        if _uses_catmap_simple_electrochemical(self.template):
            ts_species = {
                sp
                for adj in _electrochem_by_reaction(self.template).values()
                if (sp := _catmap_simple_transition_state_species(adj)) is not None
            }
            if self.grid.x_species in ts_species or self.grid.y_species in ts_species:
                return self._run_vectorized_simple_electrochemical_fallback(
                    nx=nx,
                    ny=ny,
                    x_vals=x_vals,
                    y_vals=y_vals,
                    compute_drc=compute_drc,
                    drc_target_reaction=drc_target_reaction,
                )

        base_compiled = compile_meanfield_problem(self.template)
        model = base_compiled.build_model()
        runtime_base = base_compiled.build_runtime_parameters()
        runtime_options = base_compiled.build_runtime_options()

        species_names = tuple(model.network.species_names)
        x_idx = species_names.index(self.grid.x_species)
        y_idx = species_names.index(self.grid.y_species)
        formation_map = {
            item.species: (
                0.0 if item.formation_energy_ev is None else float(item.formation_energy_ev)
            )
            for item in self.template.thermo.species_thermo
        }
        ex0 = formation_map[self.grid.x_species]
        ey0 = formation_map[self.grid.y_species]

        total_points = nx * ny
        ex_grid, ey_grid = np.meshgrid(x_vals, y_vals, indexing="ij")
        batched_raw, batched_runtime = self._prepare_vectorized_grid_parameters(
            model=model,
            runtime_base=runtime_base,
            species_names=species_names,
            x_idx=x_idx,
            y_idx=y_idx,
            ex0=ex0,
            ey0=ey0,
            ex_grid=ex_grid,
            ey_grid=ey_grid,
        )

        n_guesses = 1 if model.n_adsorbates == 0 else 8
        temps_batch = jnp.full((total_points,), float(model.temperature), dtype=float)
        press_batch = jnp.broadcast_to(
            model.gas_partial_pressures[None, :],
            (total_points, len(model.gas_species)),
        )
        theta0 = model._coerce_adsorbate_coverages(base_compiled.initial_surface_coverages or None)
        batch_out = model.solve_steady_state_condition_batch(
            temperatures=temps_batch,
            gas_partial_pressures=press_batch,
            parameters=batched_raw,
            initial_guess=theta0,
            n_guesses=n_guesses,
            max_iterations=runtime_options.max_iterations,
            tolerance=runtime_options.tolerance,
            solver_method="multi_guess",
            return_net_rates=False,
        )
        thetas_arr = np.array(batch_out.coverages, dtype=float, copy=True)
        conv_arr = np.array(batch_out.converged, dtype=bool, copy=True)
        conv_arr &= np.all(np.isfinite(thetas_arr), axis=1)

        if not bool(np.all(conv_arr)) and model.n_adsorbates > 0:
            interior = np.asarray(theta0, dtype=float)
            if float(np.sum(interior)) >= 0.99 or bool(np.any(interior <= 1.0e-6)):
                interior = np.full(
                    (model.n_adsorbates,),
                    1.0 / float(model.n_adsorbates + 1),
                    dtype=float,
                )
            ptc_out = model.solve_steady_state_condition_batch(
                temperatures=temps_batch,
                gas_partial_pressures=press_batch,
                parameters=batched_raw,
                initial_guess=jnp.asarray(interior, dtype=float),
                max_iterations=max(runtime_options.max_iterations, 120),
                tolerance=runtime_options.tolerance,
                solver_method="ptc",
                return_net_rates=False,
            )
            ptc_thetas = np.asarray(ptc_out.coverages, dtype=float)
            ptc_conv = np.asarray(ptc_out.converged, dtype=bool) & np.all(
                np.isfinite(ptc_thetas), axis=1
            )
            take_ptc = (~conv_arr) & ptc_conv
            thetas_arr[take_ptc] = ptc_thetas[take_ptc]
            conv_arr[take_ptc] = True

        adsorbate_names = tuple(species_names[idx] for idx in model.adsorbate_indices)
        failure_reasons = self._recover_vectorized_grid_misses(
            model=model,
            base_compiled=base_compiled,
            runtime_base=runtime_base,
            runtime_options=runtime_options,
            x_vals=x_vals,
            y_vals=y_vals,
            x_idx=x_idx,
            y_idx=y_idx,
            ex0=ex0,
            ey0=ey0,
            adsorbate_names=adsorbate_names,
            thetas_arr=thetas_arr,
            conv_arr=conv_arr,
        )

        thetas_jax = jnp.asarray(np.where(np.isfinite(thetas_arr), thetas_arr, 0.0), dtype=float)
        obs_cache = getattr(model, "_descriptor_obs_jit_cache", None)
        if obs_cache is None:
            obs_cache = model._descriptor_obs_jit_cache = {}
        obs_fn = obs_cache.get(total_points)
        if obs_fn is None:

            def _eval_observables(
                th_batch: jax.Array,
                params_batch: Any,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                def _one(th: jax.Array, p: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
                    full = model.full_coverages(th)
                    rates = model.net_rates_array(th, parameters=p)
                    tofs = model.gas_source_terms(th, parameters=p)
                    return full, rates, tofs

                return jax.vmap(_one, in_axes=(0, 0))(th_batch, params_batch)

            obs_fn = jax.jit(_eval_observables)
            obs_cache[total_points] = obs_fn

        full_cov_jax, net_rates_jax, tofs_jax = obs_fn(thetas_jax, batched_runtime)
        full_cov_np = np.array(full_cov_jax, dtype=float, copy=True)
        net_rates_np = np.array(net_rates_jax, dtype=float, copy=True)
        tofs_np = np.array(tofs_jax, dtype=float, copy=True)

        invalid_mask = ~np.all(np.isfinite(thetas_arr), axis=1)
        if np.any(invalid_mask):
            full_cov_np[invalid_mask] = np.nan
            net_rates_np[invalid_mask] = np.nan
            tofs_np[invalid_mask] = np.nan
            conv_arr[invalid_mask] = False

        drc_arr = None
        if compute_drc:
            reaction_labels = tuple(model.network.reaction_labels)
            try:
                drc_jax = degree_rate_control_batch(
                    model,
                    coverages_batch=thetas_jax,
                    parameters_batch=batched_runtime,
                    target_reaction=drc_target_reaction,
                )
                drc_np = np.array(drc_jax, dtype=float, copy=True).reshape(
                    nx, ny, len(reaction_labels)
                )
            except Exception:
                # The batched sweep degrades to per-point solves; record why so
                # a broken batch path never fails silently.
                logger.debug(
                    "batched DRC sweep failed; falling back to per-point solves", exc_info=True
                )
                drc_np = np.full((nx, ny, len(reaction_labels)), np.nan, dtype=float)
                for flat_idx in range(total_points):
                    if not conv_arr[flat_idx]:
                        continue
                    ii, jj = divmod(flat_idx, ny)
                    try:
                        pt_energies = runtime_base.species_energies
                        pt_energies = pt_energies.at[x_idx].add(float(x_vals[ii]) - ex0)
                        pt_energies = pt_energies.at[y_idx].add(float(y_vals[jj]) - ey0)
                        rt_pt = dataclasses.replace(runtime_base, species_energies=pt_energies)
                        pt_drc = degree_rate_control(
                            model,
                            parameters=rt_pt,
                            target_reaction=drc_target_reaction,
                            initial_guess=jnp.asarray(thetas_arr[flat_idx], dtype=float),
                        )
                        for r_idx, label in enumerate(reaction_labels):
                            drc_np[ii, jj, r_idx] = float(pt_drc.get(label, np.nan))
                    except (ValueError, RuntimeError, ArithmeticError):
                        drc_np[ii, jj, :] = np.nan
            bad_drc = invalid_mask.reshape(nx, ny)
            drc_np[bad_drc] = np.nan
            drc_arr = {
                label: drc_np[:, :, r_idx].copy() for r_idx, label in enumerate(reaction_labels)
            }

        descriptor_values = np.stack([ex_grid, ey_grid], axis=-1)
        converged_grid = conv_arr.reshape(nx, ny)
        surface_indices = tuple(model.network.surface_indices)
        coverages_out = {
            species_names[s_idx]: full_cov_np[:, s_idx].reshape(nx, ny).copy()
            for s_idx in surface_indices
        }
        rates_out = {
            label: net_rates_np[:, r_idx].reshape(nx, ny).copy()
            for r_idx, label in enumerate(model.network.reaction_labels)
        }
        tof_out = {
            gas_name: tofs_np[:, g_idx].reshape(nx, ny).copy()
            for g_idx, gas_name in enumerate(model.gas_species)
        }

        failed_point_count = int(np.sum(~converged_grid))
        if failed_point_count:
            warnings.warn(
                f"{failed_point_count} of {total_points} sweep points failed "
                "to converge; see failure_reasons",
                stacklevel=2,
            )

        return SweepResult(
            grid=self.grid,
            descriptor_values=descriptor_values,
            surface_coverages=coverages_out,
            net_rates=rates_out,
            turnover_frequencies=tof_out,
            converged=converged_grid,
            drc=drc_arr,
            failed_point_count=failed_point_count,
            failure_reasons=failure_reasons,
        )
