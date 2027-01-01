"""Conservative cell-centred finite-volume Nernst--Planck transport."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp

from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor

from .boundary_conditions import (
    DirichletBoundary,
    FlowBulkBoundary,
    RobinBoundary,
    SurfaceReactionFlux,
)
from .electroneutral import GAS_CONSTANT_J_PER_MOL_K, charge_concentration, nernst_planck_face_flux
from .grid import FiniteVolumeGrid1D

StateMode = Literal["concentration", "log_concentration"]
HomogeneousKinetics = Callable[[jax.Array, jax.Array], jax.Array]
FastEquilibrium = Callable[[jax.Array], jax.Array]
_FVT_RHS_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)


@dataclass(frozen=True, slots=True)
class MassDiagnostics:
    """Finite-volume inventory and instantaneous conservative balance."""

    inventory_mol_m2: jax.Array
    boundary_rate_mol_m2_s: jax.Array
    homogeneous_rate_mol_m2_s: jax.Array
    balance_residual_mol_m2_s: jax.Array
    charge_inventory_mol_charge_m2: jax.Array
    minimum_concentration_mol_m3: jax.Array


@dataclass(frozen=True, slots=True)
class FiniteVolumeTransport1D:
    """One-dimensional conservative diffusion/Nernst--Planck component.

    Cell concentrations are the differential state. Every interior face flux is
    computed once and used by both adjacent cells, so cancellation and mass
    conservation hold on nonuniform grids. For stiff integration, use ``rhs``
    directly with SciPy BDF/Radau or diffrax implicit solvers, or use
    :meth:`backward_euler_residual` in a nonlinear implicit solve.
    """

    grid: FiniteVolumeGrid1D
    species: tuple[str, ...]
    diffusivities_m2_s: tuple[float, ...]
    charges: tuple[float, ...]
    bulk_boundary: DirichletBoundary | RobinBoundary | FlowBulkBoundary
    temperature_k: float = 298.15
    mobilities_mol_m2_j_s: tuple[float, ...] | None = None
    velocity_m_s: float = 0.0
    electroneutral: bool = True
    potential_gradient_v_m: float | None = None
    state_mode: StateMode = "concentration"
    concentration_floor_mol_m3: float = 1.0e-30
    kinetic_homogeneous: HomogeneousKinetics | None = None
    fast_equilibrium: FastEquilibrium | None = None

    def __post_init__(self) -> None:
        n_species = len(self.species)
        if n_species < 1 or len(set(self.species)) != n_species:
            raise ValueError("species names must be nonempty and unique")
        for name, values in (
            ("diffusivities", self.diffusivities_m2_s),
            ("charges", self.charges),
        ):
            if len(values) != n_species:
                raise ValueError(f"{name} must contain one value per species")
        if any(not math.isfinite(value) or value <= 0.0 for value in self.diffusivities_m2_s):
            raise ValueError("diffusivities must be finite and positive")
        if any(not math.isfinite(value) for value in self.charges):
            raise ValueError("charges must be finite")
        if not math.isfinite(self.temperature_k) or self.temperature_k <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(self.velocity_m_s):
            raise ValueError("velocity must be finite")
        if self.state_mode not in {"concentration", "log_concentration"}:
            raise ValueError("state_mode must be 'concentration' or 'log_concentration'")
        if self.concentration_floor_mol_m3 <= 0.0:
            raise ValueError("concentration floor must be positive")
        if self.bulk_boundary.bulk_concentrations.shape != (n_species,):
            raise ValueError("bulk boundary must contain one concentration per species")
        if self.mobilities_mol_m2_j_s is None:
            mobilities = tuple(
                value / (GAS_CONSTANT_J_PER_MOL_K * self.temperature_k)
                for value in self.diffusivities_m2_s
            )
            object.__setattr__(self, "mobilities_mol_m2_j_s", mobilities)
        elif len(self.mobilities_mol_m2_j_s) != n_species:
            raise ValueError("mobilities must contain one value per species")
        elif any(value < 0.0 or not math.isfinite(value) for value in self.mobilities_mol_m2_j_s):
            raise ValueError("mobilities must be finite and nonnegative")

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def state_shape(self) -> tuple[int, int]:
        return self.grid.n_cells, self.n_species

    def initial_concentrations(self) -> jax.Array:
        """Return the nonnegative bulk profile in every cell."""
        return jnp.broadcast_to(self.bulk_boundary.bulk_concentrations, self.state_shape)

    def to_state(self, concentrations: jax.Array) -> jax.Array:
        """Encode concentrations in the configured integration coordinates."""
        concentrations = self._validate_shape(concentrations)
        if self.state_mode == "log_concentration":
            return jnp.log(jnp.maximum(concentrations, self.concentration_floor_mol_m3))
        return concentrations

    def concentrations_from_state(self, state: jax.Array) -> jax.Array:
        """Decode a state, preserving positivity in logarithmic coordinates."""
        state = self._validate_shape(state)
        if self.state_mode == "log_concentration":
            concentrations = jnp.exp(state)
        else:
            concentrations = jnp.maximum(state, 0.0)
        if self.fast_equilibrium is not None:
            concentrations = self.fast_equilibrium(concentrations)
        return concentrations

    def _validate_shape(self, values: jax.Array) -> jax.Array:
        array = jnp.asarray(values, dtype=float)
        if array.shape != self.state_shape:
            raise ValueError(
                f"transport state must have shape {self.state_shape}, got {array.shape}"
            )
        return array

    @property
    def _diffusivities(self) -> jax.Array:
        return jnp.asarray(self.diffusivities_m2_s)

    @property
    def _mobilities(self) -> jax.Array:
        assert self.mobilities_mol_m2_j_s is not None
        return jnp.asarray(self.mobilities_mol_m2_j_s)

    @property
    def _charges(self) -> jax.Array:
        return jnp.asarray(self.charges)

    def face_fluxes(
        self,
        concentrations: jax.Array,
        *,
        surface_flux: SurfaceReactionFlux,
    ) -> jax.Array:
        """Return fluxes at all faces, oriented from surface toward bulk."""
        concentrations = self._validate_shape(concentrations)
        if surface_flux.exchange.shape != (self.n_species,):
            raise ValueError("surface flux must contain one value per species")
        diffusivities = self._diffusivities
        mobilities = self._mobilities
        charges = self._charges
        interior_fluxes = jax.vmap(
            lambda left, right, dist: nernst_planck_face_flux(
                left,
                right,
                distance=dist,
                diffusivities=diffusivities,
                mobilities=mobilities,
                charges=charges,
                velocity=self.velocity_m_s,
                potential_gradient=self.potential_gradient_v_m,
                electroneutral=self.electroneutral,
            )
        )(concentrations[:-1], concentrations[1:], self.grid.center_distances)
        boundary = self.bulk_boundary
        if isinstance(boundary, DirichletBoundary):
            bulk_flux = nernst_planck_face_flux(
                concentrations[-1],
                boundary.bulk_concentrations,
                distance=0.5 * self.grid.widths[-1],
                diffusivities=diffusivities,
                mobilities=mobilities,
                charges=charges,
                velocity=self.velocity_m_s,
                potential_gradient=self.potential_gradient_v_m,
                electroneutral=self.electroneutral,
            )
        elif isinstance(boundary, RobinBoundary):
            bulk_flux = boundary.mass_transfer_coefficients * (
                concentrations[-1] - boundary.bulk_concentrations
            )
        else:
            upwind = jnp.where(
                boundary.velocities >= 0.0,
                concentrations[-1],
                boundary.bulk_concentrations,
            )
            bulk_flux = (
                boundary.mass_transfer_coefficients
                * (concentrations[-1] - boundary.bulk_concentrations)
                + boundary.velocities * upwind
            )
        return jnp.concatenate(
            [-surface_flux.exchange[None, :], interior_fluxes, bulk_flux[None, :]], axis=0
        )

    def concentration_rhs(
        self,
        time: float | jax.Array,
        concentrations: jax.Array,
        *,
        surface_flux: SurfaceReactionFlux,
        kinetic_homogeneous: HomogeneousKinetics | None = None,
    ) -> jax.Array:
        """Return conservative ``dc/dt`` in physical concentration coordinates."""
        concentrations = self._validate_shape(concentrations)
        fluxes = self.face_fluxes(concentrations, surface_flux=surface_flux)
        source = -(fluxes[1:] - fluxes[:-1]) / self.grid.widths[:, None]
        kinetics = self.kinetic_homogeneous if kinetic_homogeneous is None else kinetic_homogeneous
        if kinetics is not None:
            homogeneous = jnp.asarray(kinetics(jnp.asarray(time), concentrations))
            if homogeneous.shape != self.state_shape:
                raise ValueError("kinetic_homogeneous must return the transport state shape")
            source = source + homogeneous
        return source

    def _raw_rhs(
        self,
        time: float | jax.Array,
        state: jax.Array,
        *,
        surface_flux: SurfaceReactionFlux,
        kinetic_homogeneous: HomogeneousKinetics | None = None,
    ) -> jax.Array:
        concentrations = self.concentrations_from_state(state)
        dc_dt = self.concentration_rhs(
            time,
            concentrations,
            surface_flux=surface_flux,
            kinetic_homogeneous=kinetic_homogeneous,
        )
        if self.state_mode == "log_concentration":
            return dc_dt / jnp.maximum(concentrations, self.concentration_floor_mol_m3)
        return dc_dt

    def rhs(
        self,
        time: float | jax.Array,
        state: jax.Array,
        *,
        surface_flux: SurfaceReactionFlux,
        kinetic_homogeneous: HomogeneousKinetics | None = None,
    ) -> jax.Array:
        """Integrator-ready RHS in concentration or positivity-preserving log state."""
        if (
            kinetic_homogeneous is None
            and self.kinetic_homogeneous is None
            and self.fast_equilibrium is None
            and not isinstance(state, jax.core.Tracer)
            and not isinstance(time, jax.core.Tracer)
            and not isinstance(surface_flux.exchange, jax.core.Tracer)
        ):
            key = identity_token(self)
            compiled = _FVT_RHS_CACHE.get(key)
            if compiled is None:
                get_model = weak_object_accessor(self)

                @jax.jit
                def _jitted_rhs(t_in: jax.Array, st_in: jax.Array, ex_in: jax.Array) -> jax.Array:
                    return cast(
                        jax.Array,
                        get_model()._raw_rhs(
                            t_in,
                            st_in,
                            surface_flux=SurfaceReactionFlux(ex_in),
                            kinetic_homogeneous=None,
                        ),
                    )

                _FVT_RHS_CACHE.set(key, _jitted_rhs, tracked_objects=(self,))
                compiled = _jitted_rhs
            return cast(
                jax.Array,
                compiled(
                    jnp.asarray(time, dtype=float),
                    jnp.asarray(state, dtype=float),
                    jnp.asarray(surface_flux.exchange, dtype=float),
                ),
            )
        return self._raw_rhs(
            time,
            state,
            surface_flux=surface_flux,
            kinetic_homogeneous=kinetic_homogeneous,
        )

    def backward_euler_residual(
        self,
        next_state: jax.Array,
        previous_state: jax.Array,
        *,
        time: float | jax.Array,
        time_step_s: float,
        surface_flux: SurfaceReactionFlux,
        kinetic_homogeneous: HomogeneousKinetics | None = None,
    ) -> jax.Array:
        """Residual for an implicit backward-Euler step."""
        if time_step_s <= 0.0:
            raise ValueError("time_step_s must be positive")
        return (
            next_state
            - previous_state
            - time_step_s
            * self.rhs(
                time,
                next_state,
                surface_flux=surface_flux,
                kinetic_homogeneous=kinetic_homogeneous,
            )
        )

    def diagnostics(
        self,
        time: float | jax.Array,
        state: jax.Array,
        *,
        surface_flux: SurfaceReactionFlux,
        kinetic_homogeneous: HomogeneousKinetics | None = None,
    ) -> MassDiagnostics:
        """Report conservative inventory, boundary/source rates, and residual."""
        concentrations = self.concentrations_from_state(state)
        fluxes = self.face_fluxes(concentrations, surface_flux=surface_flux)
        kinetics = self.kinetic_homogeneous if kinetic_homogeneous is None else kinetic_homogeneous
        homogeneous = jnp.zeros_like(concentrations)
        if kinetics is not None:
            homogeneous = jnp.asarray(kinetics(jnp.asarray(time), concentrations))
        homogeneous_rate = jnp.sum(homogeneous * self.grid.widths[:, None], axis=0)
        dc_dt = -(fluxes[1:] - fluxes[:-1]) / self.grid.widths[:, None] + homogeneous
        integrated_rate = jnp.sum(dc_dt * self.grid.widths[:, None], axis=0)
        boundary_rate = fluxes[0] - fluxes[-1]
        return MassDiagnostics(
            inventory_mol_m2=jnp.sum(concentrations * self.grid.widths[:, None], axis=0),
            boundary_rate_mol_m2_s=boundary_rate,
            homogeneous_rate_mol_m2_s=homogeneous_rate,
            balance_residual_mol_m2_s=integrated_rate - boundary_rate - homogeneous_rate,
            charge_inventory_mol_charge_m2=jnp.sum(
                charge_concentration(concentrations, self._charges) * self.grid.widths
            ),
            minimum_concentration_mol_m3=jnp.min(concentrations),
        )

    def observables(self, state: jax.Array) -> Mapping[str, jax.Array]:
        """Expose canonical transport fields for future coupled-runtime adapters."""
        concentrations = self.concentrations_from_state(state)
        return {
            "concentrations_mol_m3": concentrations,
            "surface_concentrations_mol_m3": concentrations[0],
            "bulk_cell_concentrations_mol_m3": concentrations[-1],
        }
