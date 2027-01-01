"""Potential protocols: time-dependent potential waveforms for pulse experiments.

A :class:`PotentialProtocol` is an explicit, differentiable description of the
applied potential as a function of time. It is the driving input for the pulse
electrochemistry: the potential waveform drives the dynamic surface composition
(the phase transition) and the Faradaic current, and the *shape* of the waveform
(square, asymmetric, multi-level, sinusoidal) is what the optimal-experiment
design searches over.

The protocol is a piecewise-constant (or smooth) function of time, defined by a
sequence of ``(level, duration)`` pairs. The special cases:

* **Square** -- two levels ``(V1, V2)`` with durations ``(t1, t2)``.
* **Asymmetric** -- a square with different rise/fall (modelled by a short
  transition level).
* **Multi-level** -- three or more levels (e.g. a three-level pulse that aligns
  the Cu+ / defect / CO2-recovery windows).
* **Sinusoidal** -- approximated by a fine multi-level discretisation.

The protocol is JAX-differentiable in the **level values**. The **durations**
only enter through the transition times, which are located with
``jnp.searchsorted``: with ``transition = 0`` the gradient w.r.t. durations is
identically zero (piecewise-constant selection is not differentiable), and with
``transition > 0`` the linear ramps carry piecewise-defined gradients that are
non-differentiable at the ramp-window edges. The dataclass itself is *not* a
registered JAX pytree, so pass the levels/durations as explicit traced
arguments when differentiating through a waveform.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class PotentialWaveform:
    """A time-dependent potential waveform.

    Parameters
    ----------
    levels:
        The potential levels (V vs RHE), in order.
    durations:
        The duration (s) of each level, in order. Must match ``levels``.
    transition:
        An optional transition width (s) between levels. When positive, the
        potential ramps linearly over ``transition`` seconds at each level
        boundary (an asymmetric/smooth pulse). Defaults to 0 (piecewise
        constant).

    Raises
    ------
    ValueError
        If ``levels`` and ``durations`` have different lengths, or a duration is
        negative.
    """

    levels: tuple[float, ...]
    durations: tuple[float, ...]
    transition: float = 0.0

    def __post_init__(self) -> None:
        if len(self.levels) != len(self.durations):
            raise ValueError(
                f"levels ({len(self.levels)}) and durations ({len(self.durations)}) must match"
            )
        if not self.levels:
            raise ValueError("PotentialProtocol requires at least one level")
        if any(d < 0.0 for d in self.durations):
            raise ValueError(f"durations must be non-negative, got {self.durations}")
        if self.transition < 0.0:
            raise ValueError(f"transition must be non-negative, got {self.transition}")

    @property
    def total_duration(self) -> float:
        """The total duration of the waveform (s)."""
        return float(sum(self.durations))

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    def level_boundaries(self) -> jax.Array:
        """The cumulative time boundaries between levels (length ``n_levels + 1``)."""
        return jnp.concatenate(
            [jnp.zeros(1, dtype=float), jnp.cumsum(jnp.asarray(self.durations, dtype=float))]
        )

    def potential_at(self, times: jax.Array) -> jax.Array:
        """The potential (V) at each time in ``times``.

        For a piecewise-constant protocol (``transition = 0``) this is a step
        function. For a smooth protocol (``transition > 0``) the potential ramps
        linearly over ``transition`` seconds at each level boundary.

        Differentiability: gradients flow through the level values. The level
        *selection* uses ``jnp.searchsorted``, so with ``transition = 0`` the
        gradient w.r.t. the durations is identically zero; with ``transition > 0``
        the ramp interpolation carries piecewise gradients w.r.t. the durations
        that are undefined exactly at the ramp-window edges.
        """
        times = jnp.asarray(times, dtype=float)
        boundaries = self.level_boundaries()
        levels = jnp.asarray(self.levels, dtype=float)
        # The level index at each time (the number of boundaries crossed).
        # For a time t, the index is the number of boundaries <= t, clipped to
        # [0, n_levels - 1].
        index = jnp.searchsorted(boundaries, times, side="right") - 1
        index = jnp.clip(index, 0, self.n_levels - 1)
        potential = levels[index]
        if self.transition > 0.0:
            # Apply the linear ramp at each interior boundary.
            potential = self._apply_transitions(times, potential, boundaries, levels)
        return potential

    def _apply_transitions(
        self, times: jax.Array, potential: jax.Array, boundaries: jax.Array, levels: jax.Array
    ) -> jax.Array:
        """Apply the linear ramp at each interior level boundary."""
        half = 0.5 * self.transition
        for i in range(1, self.n_levels):
            boundary = boundaries[i]
            left_level = levels[i - 1]
            right_level = levels[i]
            # The ramp region: [boundary - half, boundary + half].
            in_ramp = (times >= boundary - half) & (times <= boundary + half)
            # The linear interpolation across the ramp.
            fraction = (times - (boundary - half)) / (2.0 * half)
            fraction = jnp.clip(fraction, 0.0, 1.0)
            ramp = left_level + (right_level - left_level) * fraction
            potential = jnp.where(in_ramp, ramp, potential)
        return potential

    def sample(self, num_points: int) -> tuple[jax.Array, jax.Array]:
        """Sample the waveform at ``num_points`` evenly-spaced times.

        Returns ``(times, potentials)``.
        """
        times = jnp.linspace(0.0, self.total_duration, int(num_points))
        return times, self.potential_at(times)

    @classmethod
    def square(cls, v1: float, v2: float, t1: float, t2: float) -> PotentialWaveform:
        """A two-level square wave."""
        return cls(levels=(v1, v2), durations=(t1, t2))

    @classmethod
    def multi_level(cls, levels: Sequence[float], durations: Sequence[float]) -> PotentialWaveform:
        """A multi-level pulse."""
        return cls(levels=tuple(levels), durations=tuple(durations))

    @classmethod
    def sinusoidal(
        cls,
        center: float,
        amplitude: float,
        period: float,
        n_periods: int = 1,
        n_points: int = 200,
    ) -> PotentialWaveform:
        """A sinusoidal waveform, approximated by a fine multi-level discretisation."""
        total = period * n_periods
        times = jnp.linspace(0.0, total, int(n_points))
        values = center + amplitude * jnp.sin(2.0 * jnp.pi * times / period)
        # Convert the smooth waveform to a piecewise-constant protocol by
        # sampling it at ``n_points`` levels.
        level_values = tuple(float(v) for v in values)
        level_durations = [total / n_points] * n_points
        return cls(levels=level_values, durations=tuple(level_durations))


PotentialProtocol = PotentialWaveform
