"""Boundary conditions and shared surface-reaction flux values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class SurfaceReactionFlux:
    """The single surface exchange quantity shared with microkinetics.

    ``exchange`` is ``Gamma * sum_r(nu_ir * r_r)`` and the transport boundary
    uses it directly as ``N_i(0) = -exchange_i``. Positive values therefore
    denote removal from the transport domain.
    """

    exchange: jax.Array

    def __post_init__(self) -> None:
        object.__setattr__(self, "exchange", jnp.asarray(self.exchange, dtype=float))
        if self.exchange.ndim != 1:
            raise ValueError("surface exchange flux must be a one-dimensional species vector")

    @classmethod
    def from_reaction_rates(
        cls,
        *,
        site_density_mol_m2: float,
        stoichiometric_coefficients: jax.Array,
        reaction_rates_per_site_s: jax.Array,
    ) -> SurfaceReactionFlux:
        """Construct exactly ``Gamma * nu @ rates`` without a second flux model."""
        stoichiometry = jnp.asarray(stoichiometric_coefficients, dtype=float)
        rates = jnp.asarray(reaction_rates_per_site_s, dtype=float)
        if stoichiometry.ndim != 2:
            raise ValueError("stoichiometric_coefficients must have shape (species, reactions)")
        if rates.ndim != 1 or rates.shape[0] != stoichiometry.shape[1]:
            raise ValueError("reaction rates must match the reaction axis of stoichiometry")
        if site_density_mol_m2 < 0.0:
            raise ValueError("site density must be nonnegative")
        return cls(site_density_mol_m2 * (stoichiometry @ rates))


class BulkBoundaryCondition(Protocol):
    """Marker protocol for finite-volume bulk boundary conditions."""

    bulk_concentrations: jax.Array


@dataclass(frozen=True, slots=True)
class DirichletBoundary:
    """Fixed concentration at the bulk boundary face."""

    bulk_concentrations: jax.Array

    def __post_init__(self) -> None:
        values = jnp.asarray(self.bulk_concentrations, dtype=float)
        if values.ndim != 1 or bool(jnp.any(values < 0.0)):
            raise ValueError("bulk concentrations must be a nonnegative species vector")
        object.__setattr__(self, "bulk_concentrations", values)


@dataclass(frozen=True, slots=True)
class RobinBoundary:
    """Mass-transfer boundary ``N(L) = k_m * (c(L)-c_bulk)``."""

    bulk_concentrations: jax.Array
    mass_transfer_coefficients: jax.Array

    def __post_init__(self) -> None:
        concentrations = jnp.asarray(self.bulk_concentrations, dtype=float)
        coefficients = jnp.asarray(self.mass_transfer_coefficients, dtype=float)
        if concentrations.ndim != 1 or coefficients.shape != concentrations.shape:
            raise ValueError("Robin boundary vectors must have the same species shape")
        if bool(jnp.any(concentrations < 0.0)) or bool(jnp.any(coefficients < 0.0)):
            raise ValueError("Robin concentrations and coefficients must be nonnegative")
        object.__setattr__(self, "bulk_concentrations", concentrations)
        object.__setattr__(self, "mass_transfer_coefficients", coefficients)


@dataclass(frozen=True, slots=True)
class FlowBulkBoundary:
    """Open bulk reservoir with transfer and deterministic upwind flow."""

    bulk_concentrations: jax.Array
    mass_transfer_coefficients: jax.Array
    velocities: jax.Array

    def __post_init__(self) -> None:
        concentrations = jnp.asarray(self.bulk_concentrations, dtype=float)
        coefficients = jnp.asarray(self.mass_transfer_coefficients, dtype=float)
        velocities = jnp.asarray(self.velocities, dtype=float)
        if concentrations.ndim != 1:
            raise ValueError("flow boundary concentrations must be a species vector")
        if coefficients.shape != concentrations.shape or velocities.shape != concentrations.shape:
            raise ValueError("flow boundary vectors must have the same species shape")
        if bool(jnp.any(concentrations < 0.0)) or bool(jnp.any(coefficients < 0.0)):
            raise ValueError("flow boundary concentrations and coefficients must be nonnegative")
        object.__setattr__(self, "bulk_concentrations", concentrations)
        object.__setattr__(self, "mass_transfer_coefficients", coefficients)
        object.__setattr__(self, "velocities", velocities)


@dataclass(frozen=True, slots=True)
class FirstOrderSurfaceReaction:
    """First-order uptake law with exact half-cell diffusion reconstruction.

    This small reference coupling evaluates the reaction once and returns a
    :class:`SurfaceReactionFlux`; the finite-volume boundary consumes that same
    object. It is intended for analytic checks and simple microkinetic adapters.
    """

    rate_constants_m_s: jax.Array

    def __post_init__(self) -> None:
        values = jnp.asarray(self.rate_constants_m_s, dtype=float)
        if values.ndim != 1 or bool(jnp.any(values < 0.0)):
            raise ValueError("first-order rate constants must be a nonnegative vector")
        object.__setattr__(self, "rate_constants_m_s", values)

    def evaluate(
        self,
        first_cell_concentrations: jax.Array,
        *,
        diffusivities: jax.Array,
        surface_distance: float | jax.Array,
    ) -> SurfaceReactionFlux:
        resistance = self.rate_constants_m_s * surface_distance / diffusivities
        exchange = self.rate_constants_m_s * first_cell_concentrations / (1.0 + resistance)
        return SurfaceReactionFlux(exchange)
