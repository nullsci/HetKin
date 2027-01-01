#!/usr/bin/env python3
"""Experimental hybrid KMC-ODE coupling (kmos ``kmc_odes`` style).

**EXPERIMENTAL** — this module is a minimal, honest implementation of the
hybrid KMC / mean-field-ODE scheme, not a production solver.  Design notes:

- KMC phases run the ordinary serial KMC event loop (never jitted at the
  loop level); ODE phases integrate the *mean-field rate equations* of the
  same mechanism (Langmuir kinetics with the exact KMC per-slot rate
  constants and slot multiplicities), which is the standard kmos hybrid
  approximation: fast quasi-equilibrated processes are advanced in bulk by
  the ODE while the slow processes continue to be sampled exactly by KMC.

- The ODE phase advances the *hybrid clock* only; the discrete KMC state is
  left untouched (the ODE covers superbasin-like fast dynamics).  On
  switch-back the KMC resumes from its discrete state, which may differ from
  the ODE coverage — a known approximation of the hybrid scheme.

- Switching criterion: the ratio of the fastest to the slowest mean-field
  process rate (timescale separation).  When the ratio exceeds
  ``timescale_separation_ratio`` the fast processes are treated as
  quasi-equilibrated and the ODE phase is entered.

Supported modes:

- ``"kmc_only"`` — plain KMC; reproduces ``EventDrivenKMC.run`` exactly.
- ``"ode_only"`` — pure mean-field ODE integration from the current coverage.
- ``"adaptive"`` — interleaves KMC windows and ODE segments.

Coverage ordering follows ``kmc.coverage_species`` (surface species in
mechanism order, then ``"empty"``).  Pattern (3+ site) steps use an
independent-site mean-field closure when every transformed node has an
explicit species code and the pattern has no site-type constraints or
state-dependent rate modifiers.  Unsupported patterns raise
``NotImplementedError`` instead of being silently approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core._cache import BoundedIdentityCache, identity_token
from hetkin.core.units import K_B_EV
from hetkin.lattice.traces import build_step_slot_ranges

if TYPE_CHECKING:
    from hetkin.lattice.engine import EventDrivenKMC

__all__ = [
    "HybridConfig",
    "HybridMode",
    "HybridResult",
    "HybridSegment",
    "integrate_meanfield",
    "meanfield_rate_vector",
    "meanfield_rhs",
    "run_hybrid",
    "timescale_separation",
]


class HybridMode(str, Enum):
    """Operating mode of the hybrid KMC-ODE scheme."""

    KMC_ONLY = "kmc_only"
    ODE_ONLY = "ode_only"
    ADAPTIVE = "adaptive"


@dataclass(frozen=True, slots=True)
class HybridConfig:
    """Configuration of the hybrid KMC-ODE scheme (experimental).

    Attributes
    ----------
    mode:
        One of ``"kmc_only"``, ``"ode_only"``, ``"adaptive"``.
    kmc_window_steps:
        KMC events executed between switching evaluations (adaptive mode).
    ode_dt:
        Euler time step of the mean-field ODE phase.
    ode_max_segment_time:
        Maximum physical time per ODE segment; ``None`` derives it from the
        slowest estimated process rate (``5 / slowest_rate``).
    ode_min_segment_time:
        Lower clamp on the derived ODE segment length.
    timescale_separation_ratio:
        Switch to the ODE phase when
        ``max_rate / min_rate >= ratio`` (adaptive mode).
    min_kmc_events:
        Minimum number of KMC events executed before the first switch is
        allowed (avoids switching during the initial transient).
    """

    mode: str = "adaptive"
    kmc_window_steps: int = 2000
    ode_dt: float = 0.01
    ode_max_segment_time: float | None = None
    ode_min_segment_time: float = 1.0e-4
    timescale_separation_ratio: float = 10.0
    min_kmc_events: int = 500


@dataclass(frozen=True, slots=True)
class HybridSegment:
    """One phase of a hybrid run.

    Attributes
    ----------
    kind:
        ``"kmc"`` or ``"ode"``.
    start_time:
        Hybrid-clock time at the start of the segment (s).
    end_time:
        Hybrid-clock time at the end of the segment (s).
    n_kmc_events:
        KMC events executed during the segment (0 for ODE segments).
    """

    kind: str
    start_time: float
    end_time: float
    n_kmc_events: int


@dataclass(slots=True)
class HybridResult:
    """Trajectory produced by :func:`run_hybrid`.

    Attributes
    ----------
    times:
        1-D hybrid-clock times (s), strictly increasing, offset from the
        initial ``kmc.time``.
    coverages:
        2-D array ``(n_points, n_species + 1)`` in ``kmc.coverage_species``
        order.
    segments:
        Sequence of KMC/ODE phase segments.
    switches:
        Number of KMC -> ODE switches performed (adaptive mode).
    mode:
        The effective operating mode.
    """

    times: np.ndarray
    coverages: np.ndarray
    segments: tuple[HybridSegment, ...]
    switches: int
    mode: str


def _coverage_row(kmc: EventDrivenKMC) -> np.ndarray:
    """Coverage vector in ``kmc.coverage_species`` order."""
    coverages = kmc.coverages()
    return np.asarray([coverages[token] for token in kmc.coverage_species], dtype=np.float64)


def _step_base_rate(kmc: EventDrivenKMC, step: Any) -> float:
    """Per-slot base rate of a mechanism step (mirrors the KMC convention)."""
    barrier = max(float(step.activation_energy), 0.0)
    thermal = math.exp(-barrier / (K_B_EV * kmc.temperature)) if barrier > 0.0 else 1.0
    gas_factor = 1.0
    if step.gas_reactants:
        gas_factor = kmc.pressure_bar
        for token in step.gas_reactants:
            gas_factor *= kmc.gas_composition.get(token, 0.0)
    return float(step.pre_exponential) * thermal * gas_factor


def _coverage_index(kmc: EventDrivenKMC, code: int) -> int:
    """Coverage-vector index of a species code (0 -> "empty" slot)."""
    if code == 0:
        return len(kmc.surface_species)
    return code - 1


def _pattern_meanfield_terms(kmc: EventDrivenKMC, step: Any) -> tuple[tuple[int, ...], np.ndarray]:
    """Return pattern occupancy factors and coverage stoichiometry.

    The closure is exact under the same independent-site assumption used by
    classic hybrid steps: each explicit node requirement contributes its
    coverage, wildcard bystanders are marginalized, and only reactant-role
    nodes contribute stoichiometry.
    """
    from hetkin.lattice.pattern_matching import ReactionPattern

    pattern = step.reaction_pattern
    if not isinstance(pattern, ReactionPattern) or pattern.arity <= 2:
        raise TypeError("_pattern_meanfield_terms requires a 3+ site ReactionPattern")
    if any(node.site_type is not None for node in pattern.all_nodes):
        raise NotImplementedError(
            "the hybrid ODE phase cannot represent site-type-constrained reaction patterns "
            "with aggregate coverages"
        )
    if any(node.species < 0 for node in pattern.reactant_nodes):
        raise NotImplementedError(
            "the hybrid ODE phase requires an explicit species on every transformed "
            "reaction-pattern node"
        )

    max_code = len(kmc.surface_species)
    required_codes: list[int] = []
    for node in pattern.all_nodes:
        if node.species < 0:  # wildcard bystander: marginalized probability = 1
            continue
        if node.species > max_code:
            raise ValueError(
                f"reaction pattern species code {node.species} is outside the KMC coverage map"
            )
        required_codes.append(node.species)

    nu = np.zeros(len(kmc.coverage_species), dtype=np.float64)
    for node, product_code in zip(pattern.reactant_nodes, pattern.product_species, strict=True):
        if product_code < 0 or product_code > max_code:
            raise ValueError(
                f"reaction pattern product code {product_code} is outside the KMC coverage map"
            )
        nu[_coverage_index(kmc, product_code)] += 1.0
        nu[_coverage_index(kmc, node.species)] -= 1.0
    return tuple(required_codes), nu


def _validate_pattern_rate_closure(kmc: EventDrivenKMC) -> None:
    """Reject state-dependent pattern rates that the ODE cannot preserve."""
    if kmc._activation_energy_hook is not None:
        raise NotImplementedError(
            "the hybrid ODE phase does not support reaction patterns with an "
            "activation-energy hook"
        )
    pair_terms = kmc.cluster_expansion.pair_energies.values()
    cluster_terms = (cluster.energy_ev for cluster in kmc.cluster_expansion.clusters)
    if (
        any(float(value) != 0.0 for value in (*pair_terms, *cluster_terms))
        or getattr(kmc, "_general_ce", None) is not None
    ):
        raise NotImplementedError(
            "the hybrid ODE phase does not support reaction patterns with "
            "state-dependent lattice interactions"
        )


def _meanfield_coefficients(
    kmc: EventDrivenKMC,
) -> tuple[list[float], list[float], list[np.ndarray], list[tuple[int, ...]]]:
    """(base_rates, slot_factors, stoichiometry, reactant_code_rows) per step."""
    if kmc._has_pattern_events:
        _validate_pattern_rate_closure(kmc)
    ranges, _total = build_step_slot_ranges(kmc)
    n_cov = len(kmc.coverage_species)
    base_rates: list[float] = []
    slot_factors: list[float] = []
    stoichiometry: list[np.ndarray] = []
    reactant_codes: list[tuple[int, ...]] = []
    for j, step in enumerate(kmc.mechanism):
        base_rates.append(_step_base_rate(kmc, step))
        start, end = ranges[j]
        slot_factors.append((end - start) / kmc.lattice.size)
        pattern = getattr(step, "reaction_pattern", None)
        if pattern is not None and int(getattr(pattern, "arity", 0)) > 2:
            codes, nu = _pattern_meanfield_terms(kmc, step)
            reactant_codes.append(codes)
            stoichiometry.append(nu)
            continue

        surface_reactants = tuple(step.surface_reactants)
        codes = tuple(kmc._token_to_code[token] for token in surface_reactants)
        reactant_codes.append(codes)
        nu = np.zeros(n_cov, dtype=np.float64)
        for token in step.surface_products:
            nu[_coverage_index(kmc, kmc._token_to_code[token])] += 1.0
        for token in surface_reactants:
            nu[_coverage_index(kmc, kmc._token_to_code[token])] -= 1.0
        stoichiometry.append(nu)
    return base_rates, slot_factors, stoichiometry, reactant_codes


def meanfield_rate_vector(kmc: EventDrivenKMC, theta: Any) -> jax.Array:
    """Mean-field (Langmuir) total rates per mechanism step.

    ``r_j(theta) = k_j * slot_factor_j * prod_reactants theta`` where
    ``k_j`` is the per-slot base rate and ``slot_factor_j`` is the number of
    event slots of step ``j`` per lattice site, so that the mean-field total
    propensity matches the KMC propensity when all sites are independent.
    """
    base_rates, slot_factors, _stoich, reactant_code_rows = _meanfield_coefficients(kmc)
    theta = jnp.asarray(theta, dtype=float)
    rates = []
    for base_rate, slot_factor, codes in zip(
        base_rates, slot_factors, reactant_code_rows, strict=True
    ):
        product = jnp.asarray(1.0, dtype=float)
        for code in codes:
            product = product * theta[_coverage_index(kmc, code)]
        rates.append(base_rate * slot_factor * product)
    return jnp.stack(rates)


def meanfield_rhs(kmc: EventDrivenKMC, theta: Any) -> jax.Array:
    """Mean-field ODE right-hand side ``d(theta)/dt = nu . r(theta)``."""
    _base, _factors, stoichiometry, _codes = _meanfield_coefficients(kmc)
    rates = meanfield_rate_vector(kmc, theta)
    rhs = jnp.zeros(len(kmc.coverage_species), dtype=float)
    for nu, rate in zip(stoichiometry, rates, strict=True):
        rhs = rhs + jnp.asarray(nu, dtype=float) * rate
    return rhs


def integrate_meanfield(
    kmc: EventDrivenKMC,
    theta0: Any,
    *,
    dt: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-Euler integration of the mean-field ODE.

    Parameters
    ----------
    theta0:
        Initial coverage vector in ``kmc.coverage_species`` order.
    dt:
        Time step (s).
    n_steps:
        Number of Euler steps.

    Returns
    -------
    ``(times, thetas)`` with shapes ``(n_steps + 1,)`` and
    ``(n_steps + 1, n_cov)``; coverages are clipped to ``[0, 1]`` and
    renormalized so they sum to one at every step.
    """
    if float(dt) <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    theta = jnp.asarray(theta0, dtype=float)

    # ``dt`` is a dynamic argument so the same compiled step serves any step
    # size; the graph bakes in ``kmc.temperature`` (via ``meanfield_rhs`` /
    # ``_step_base_rate``), so the per-instance cache is keyed by temperature
    # and hook identity -- a temperature change triggers exactly one
    # recompile instead of compiling on every ``integrate_meanfield`` call.
    def euler_step(current: jax.Array, dt_value: jax.Array) -> jax.Array:
        updated = current + dt_value * meanfield_rhs(kmc, current)
        updated = jnp.clip(updated, 0.0, 1.0)
        total = jnp.sum(updated)
        return jnp.where(total > 0.0, updated / total, updated)

    cache = getattr(kmc, "_hybrid_euler_jit", None)
    if not isinstance(cache, BoundedIdentityCache):
        cache = kmc._hybrid_euler_jit = BoundedIdentityCache(maxsize=32)
    hook = kmc._activation_energy_hook
    key = (float(kmc.temperature), identity_token(hook))
    euler_step_jit = cache.get(key)
    if euler_step_jit is None:
        euler_step_jit = jax.jit(euler_step)
        cache.set(key, euler_step_jit, tracked_objects=(hook,))

    dt_arr = jnp.asarray(dt, dtype=float)
    thetas = np.zeros((n_steps + 1, theta.shape[0]), dtype=np.float64)
    thetas[0] = np.asarray(theta, dtype=np.float64)
    for k in range(n_steps):
        theta = euler_step_jit(theta, dt_arr)
        thetas[k + 1] = np.asarray(theta, dtype=np.float64)
    times = np.arange(n_steps + 1, dtype=np.float64) * float(dt)
    return times, thetas


def timescale_separation(rate_vector: Any, *, floor: float = 1.0e-300) -> float:
    """Ratio of the fastest to the slowest positive process rate.

    Returns ``0.0`` when no positive rates exist (no switch can be based on
    the criterion).
    """
    rates = np.asarray(rate_vector, dtype=float)
    positive = rates[rates > float(floor)]
    if positive.size == 0:
        return 0.0
    return float(positive.max() / positive.min())


def _ode_segment_time(cfg: HybridConfig, rates: Any) -> float:
    """Derive the ODE segment length from the slowest estimated rate."""
    if cfg.ode_max_segment_time is not None:
        return float(cfg.ode_max_segment_time)
    rates_np = np.asarray(rates, dtype=float)
    positive = rates_np[rates_np > 0.0]
    slowest = float(positive.min()) if positive.size else 1.0
    return max(float(cfg.ode_min_segment_time), 5.0 / max(slowest, 1.0e-30))


def run_hybrid(
    kmc: EventDrivenKMC,
    *,
    target_time: float,
    config: HybridConfig | None = None,
    max_kmc_events: int | None = None,
) -> HybridResult:
    """Run the hybrid KMC-ODE scheme.

    Parameters
    ----------
    kmc:
        KMC instance.  KMC phases advance it in place; ODE phases do not
        mutate its state or clock.
    target_time:
        Physical time budget of the hybrid run (s), measured from the
        current ``kmc.time`` on the hybrid clock.
    config:
        :class:`HybridConfig`; defaults to ``HybridConfig(mode="adaptive")``.
    max_kmc_events:
        Optional cap on the total number of KMC events executed.
    """
    cfg = config or HybridConfig()
    if float(target_time) <= 0.0:
        raise ValueError(f"target_time must be > 0, got {target_time}")
    if cfg.kmc_window_steps < 1:
        raise ValueError(f"kmc_window_steps must be >= 1, got {cfg.kmc_window_steps}")
    if cfg.ode_dt <= 0.0:
        raise ValueError(f"ode_dt must be > 0, got {cfg.ode_dt}")

    # ``mode`` is a :class:`HybridMode` member or the equivalent string.
    mode = cfg.mode.value if isinstance(cfg.mode, HybridMode) else str(cfg.mode).strip().lower()
    if mode not in {member.value for member in HybridMode}:
        raise ValueError(f"unknown hybrid mode {mode!r}; choose from {sorted(HybridMode)}")
    if mode == HybridMode.KMC_ONLY.value:
        return _run_kmc_only(kmc, target_time, max_kmc_events, cfg)
    if mode == HybridMode.ODE_ONLY.value:
        return _run_ode_only(kmc, target_time, cfg)
    return _run_adaptive(kmc, target_time, max_kmc_events, cfg)


def _run_kmc_only(
    kmc: EventDrivenKMC,
    target_time: float,
    max_kmc_events: int | None,
    cfg: HybridConfig,
) -> HybridResult:
    """Pure-KMC limit: reproduces plain ``EventDrivenKMC.run``."""
    start = kmc.time
    times = [start]
    coverages = [_coverage_row(kmc)]
    events = 0
    while kmc.time - start < target_time:
        if max_kmc_events is not None and events >= max_kmc_events:
            break
        window = cfg.kmc_window_steps
        if max_kmc_events is not None:
            window = min(window, max_kmc_events - events)
        executed = kmc.run(steps=window)
        if executed == 0:
            break
        events += executed
        times.append(kmc.time)
        coverages.append(_coverage_row(kmc))
    return HybridResult(
        times=np.asarray(times, dtype=np.float64),
        coverages=np.stack(coverages, axis=0),
        segments=(HybridSegment("kmc", start, kmc.time, events),),
        switches=0,
        mode="kmc_only",
    )


def _run_ode_only(
    kmc: EventDrivenKMC,
    target_time: float,
    cfg: HybridConfig,
) -> HybridResult:
    """Pure-ODE limit: deterministic mean-field integration."""
    theta0 = _coverage_row(kmc)
    n_steps = max(1, int(math.ceil(target_time / cfg.ode_dt)))
    times, thetas = integrate_meanfield(kmc, theta0, dt=cfg.ode_dt, n_steps=n_steps)
    segment_time = float(times[-1])
    return HybridResult(
        times=np.asarray(kmc.time + times, dtype=np.float64),
        coverages=thetas,
        segments=(HybridSegment("ode", kmc.time, kmc.time + segment_time, 0),),
        switches=0,
        mode="ode_only",
    )


def _run_adaptive(
    kmc: EventDrivenKMC,
    target_time: float,
    max_kmc_events: int | None,
    cfg: HybridConfig,
) -> HybridResult:
    """Adaptive interleaving of KMC windows and mean-field ODE segments."""
    start = kmc.time
    hybrid_time = start
    times = [start]
    coverages = [_coverage_row(kmc)]
    segments: list[HybridSegment] = []
    switches = 0
    kmc_events = 0

    while hybrid_time < start + target_time:
        if max_kmc_events is not None and kmc_events >= max_kmc_events:
            break
        # --- KMC window ---
        window = cfg.kmc_window_steps
        if max_kmc_events is not None:
            window = min(window, max_kmc_events - kmc_events)
        kmc_time_at_resume = kmc.time
        executed = kmc.run(steps=window)
        if executed == 0:
            break
        kmc_events += executed
        hybrid_time += kmc.time - kmc_time_at_resume
        theta = _coverage_row(kmc)
        times.append(hybrid_time)
        coverages.append(theta)
        segments.append(
            HybridSegment(
                "kmc", hybrid_time - (kmc.time - kmc_time_at_resume), hybrid_time, executed
            )
        )

        # --- switching criterion ---
        if kmc_events < cfg.min_kmc_events:
            continue
        rates = np.asarray(meanfield_rate_vector(kmc, theta), dtype=np.float64)
        if timescale_separation(rates) < cfg.timescale_separation_ratio:
            continue
        remaining = start + target_time - hybrid_time
        if remaining <= 1.0e-12:
            continue
        segment_time = min(_ode_segment_time(cfg, rates), remaining)
        n_steps = max(1, int(math.ceil(segment_time / cfg.ode_dt)))
        seg_times, seg_thetas = integrate_meanfield(kmc, theta, dt=cfg.ode_dt, n_steps=n_steps)
        stride = max(1, n_steps // 20)
        for k in range(stride, n_steps + 1, stride):
            times.append(hybrid_time + float(seg_times[k]))
            coverages.append(np.asarray(seg_thetas[k], dtype=np.float64))
        if n_steps % stride != 0:
            times.append(hybrid_time + segment_time)
            coverages.append(np.asarray(seg_thetas[-1], dtype=np.float64))
        hybrid_time += segment_time
        segments.append(HybridSegment("ode", hybrid_time - segment_time, hybrid_time, 0))
        switches += 1

    return HybridResult(
        times=np.asarray(times, dtype=np.float64),
        coverages=np.stack(coverages, axis=0),
        segments=tuple(segments),
        switches=switches,
        mode="adaptive",
    )
