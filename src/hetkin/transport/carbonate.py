"""Fast acid/base and carbonate equilibrium repartitioning."""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class AcidBaseEquilibrium:
    """Analytic monoprotic acid/base repartition at prescribed pH."""

    pka: float

    def fractions(self, ph: float | jax.Array) -> tuple[jax.Array, jax.Array]:
        ratio = jnp.power(10.0, jnp.asarray(ph) - self.pka)
        acid = 1.0 / (1.0 + ratio)
        return acid, ratio * acid

    def repartition(
        self, total_concentration: float | jax.Array, ph: float | jax.Array
    ) -> jax.Array:
        acid, base = self.fractions(ph)
        return jnp.stack((total_concentration * acid, total_concentration * base), axis=-1)


@dataclass(frozen=True, slots=True)
class CarbonateEquilibrium:
    """Diprotic CO2(aq)/HCO3-/CO3-- equilibrium model."""

    pka1: float
    pka2: float
    pkw: float = 14.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.pka1, self.pka2, self.pkw)):
            raise ValueError("carbonate equilibrium constants must be finite")
        if self.pka2 <= self.pka1:
            raise ValueError("carbonate pKa2 must exceed pKa1")

    def fractions(self, ph: float | jax.Array) -> jax.Array:
        hydrogen = jnp.power(10.0, -jnp.asarray(ph))
        ka1 = 10.0**-self.pka1
        ka2 = 10.0**-self.pka2
        denominator = hydrogen * hydrogen + ka1 * hydrogen + ka1 * ka2
        return jnp.stack(
            (
                hydrogen * hydrogen / denominator,
                ka1 * hydrogen / denominator,
                ka1 * ka2 / denominator,
            ),
            axis=-1,
        )

    def repartition(
        self, total_inorganic_carbon: float | jax.Array, ph: float | jax.Array
    ) -> jax.Array:
        return jnp.asarray(total_inorganic_carbon)[..., None] * self.fractions(ph)

    def alkalinity(self, total_inorganic_carbon: float, ph: float) -> float:
        fractions = self.fractions(ph)
        hydrogen = 10.0**-ph
        hydroxide = 10.0 ** (ph - self.pkw)
        carbonate_alkalinity = total_inorganic_carbon * (
            float(fractions[1]) + 2.0 * float(fractions[2])
        )
        return float(carbonate_alkalinity + hydroxide - hydrogen)

    def solve_ph(
        self,
        *,
        total_inorganic_carbon: float,
        alkalinity: float,
        bracket: tuple[float, float] = (0.0, 14.0),
    ) -> float:
        """Robustly recover pH from total carbon and alkalinity using Brent's method."""
        from scipy.optimize import brentq  # type: ignore[import-untyped]

        if total_inorganic_carbon < 0.0:
            raise ValueError("total inorganic carbon must be nonnegative")
        low, high = bracket
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("pH bracket must contain two finite increasing values")

        def residual(ph: float) -> float:
            return self.alkalinity(total_inorganic_carbon, ph) - alkalinity

        low_value = residual(low)
        high_value = residual(high)
        if low_value == 0.0:
            return low
        if high_value == 0.0:
            return high
        if low_value * high_value > 0.0:
            raise ValueError("alkalinity does not have a root in the requested pH bracket")
        return float(brentq(residual, low, high, xtol=1.0e-12, rtol=1.0e-12))
