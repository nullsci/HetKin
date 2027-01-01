"""1D diffusion-migration boundary layer (Nernst-Planck).

A :class:`BoundaryLayer` is a conservative 1D model of the electrolyte between
an electrode surface and a fixed bulk reservoir. It solves the Nernst--Planck
conservation equation using face fluxes::

    dc_i/dt = -dN_i/dx + R_i
    N_i = -D_i dc_i/dx - (z_i D_i F / (R T)) c_i dV/dx

with the boundary conditions:

* **Surface (x = 0)** -- the diffusive+migrative flux equals the (electrode)
  surface flux, which is the Faradaic current divided by the charge number.
* **Bulk (x = L)** -- the concentration is held at the bulk value (H-cell) or a
  convective (flow-cell) value.

This is the mass-transfer coupling that connects the electrode-surface
microkinetics (the MKM/KMC) to the bulk: the local concentration at the surface
(and hence the local pH, from the OH- concentration) is set by the balance
between the Faradaic consumption and the diffusion-migration supply from the
bulk.

This helper uses a conservative 1D face-flux discretisation with a fixed bulk
concentration, prescribed surface flux, and prescribed linear potential
gradient. It is intentionally a boundary-layer helper, not a multidimensional
electrolyte or Poisson solver.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp

from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.units import FARADAY, GAS_CONSTANT_J

# Faraday constant (C/mol) and the gas constant (J/mol/K).
_FARADAY_C_PER_MOL = FARADAY
_GAS_CONSTANT_J_PER_MOL_K = GAS_CONSTANT_J

_BL_SOLVER_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_BL_SS_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_BL_LOG_SS_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)


def _compute_boundary_layer_source_terms(
    concentrations: jax.Array,
    *,
    dx: float | jax.Array,
    diffusivities: jax.Array,
    migration_coeff: jax.Array,
    potential_gradient: float | jax.Array,
    surface_fluxes: jax.Array,
    bulk_concentrations: jax.Array | None = None,
    bulk_mass_transfer_coefficients: jax.Array | None = None,
    reaction_source: Callable[[jax.Array], jax.Array] | None = None,
    surface_supply_conductances: jax.Array | None = None,
    surface_supply_concentrations: jax.Array | None = None,
) -> jax.Array:
    """Shared FVM Nernst-Planck RHS for fixed Dirichlet or Robin Sherwood bulk BCs."""
    concentration_gradient = (concentrations[1:] - concentrations[:-1]) / dx
    face_concentration = 0.5 * (concentrations[1:] + concentrations[:-1])
    internal_fluxes = -diffusivities * concentration_gradient - (
        migration_coeff * face_concentration * potential_gradient
    )
    surface_face_flux = -surface_fluxes
    if surface_supply_conductances is not None and surface_supply_concentrations is not None:
        surface_face_flux = surface_face_flux + surface_supply_conductances * (
            surface_supply_concentrations - concentrations[0]
        )
    surface_row = -(internal_fluxes[0] - surface_face_flux) / (0.5 * dx)
    rows: list[jax.Array] = [surface_row[None, :]]
    if concentrations.shape[0] > 2:
        rows.append(-(internal_fluxes[1:] - internal_fluxes[:-1]) / dx)

    if bulk_mass_transfer_coefficients is not None and bulk_concentrations is not None:
        bulk_face_flux = bulk_mass_transfer_coefficients * (
            concentrations[-1] - bulk_concentrations
        )
        bulk_row = -(bulk_face_flux - internal_fluxes[-1]) / (0.5 * dx)
        rows.append(bulk_row[None, :])
        source = jnp.concatenate(rows, axis=0)
        if reaction_source is not None:
            source = source + jnp.asarray(reaction_source(concentrations), dtype=float)
        return source

    top_rows = jnp.concatenate(rows, axis=0)
    if reaction_source is not None:
        rxn = jnp.asarray(reaction_source(concentrations), dtype=float)
        top_rows = top_rows + rxn[:-1]
    bulk_row = jnp.zeros((1, concentrations.shape[1]), dtype=float)
    return jnp.concatenate([top_rows, bulk_row], axis=0)


def _get_jitted_boundary_layer_solver(
    n_points: int,
    n_species: int,
    num_times: int,
    solver_name: str,
    *,
    has_robin: bool = False,
    reaction_source: Callable[[jax.Array], jax.Array] | None = None,
) -> Any:
    rxn_key = None if reaction_source is None else identity_token(reaction_source)
    key = (n_points, n_species, num_times, solver_name, has_robin, rxn_key)
    cached = _BL_SOLVER_CACHE.get(key)
    if cached is not None:
        return cached
    get_rxn = weak_object_accessor(reaction_source) if reaction_source is not None else None

    from diffrax import Dopri5, Kvaerno5, ODETerm, PIDController, SaveAt, diffeqsolve

    solver = Kvaerno5() if solver_name == "implicit" else Dopri5()
    stepsize_controller = PIDController(rtol=1.0e-6, atol=1.0e-8)
    max_steps = 1_000_000 if solver_name == "explicit" else 100_000

    def _rhs(_time: Any, y: jax.Array, args: tuple[Any, ...]) -> jax.Array:
        (
            dx,
            diffusivities,
            migration_coeff,
            potential_gradient,
            surface_fluxes,
            bulk_conc,
            bulk_km,
        ) = args
        conc = jnp.reshape(y, (n_points, n_species))
        source = _compute_boundary_layer_source_terms(
            conc,
            dx=dx,
            diffusivities=diffusivities,
            migration_coeff=migration_coeff,
            potential_gradient=potential_gradient,
            surface_fluxes=surface_fluxes,
            bulk_concentrations=bulk_conc if has_robin else None,
            bulk_mass_transfer_coefficients=bulk_km if has_robin else None,
            reaction_source=(lambda c: get_rxn()(c)) if get_rxn is not None else None,
        )
        return jnp.reshape(source, (-1,))

    term = ODETerm(_rhs)

    @jax.jit
    def _solve(
        y0_flat: jax.Array,
        t1: jax.Array,
        dt0: jax.Array,
        save_ts: jax.Array,
        args: tuple[Any, ...],
    ) -> jax.Array:
        solution = diffeqsolve(
            term,
            solver=solver,
            t0=0.0,
            t1=t1,
            dt0=dt0,
            y0=y0_flat,
            args=args,
            stepsize_controller=stepsize_controller,
            max_steps=max_steps,
            saveat=SaveAt(ts=save_ts),
        )
        return jnp.reshape(solution.ys, (num_times, n_points, n_species))

    _BL_SOLVER_CACHE.set(key, _solve, tracked_objects=(reaction_source,))
    return _solve


@dataclass(frozen=True)
class BoundaryLayer:
    """A 1D diffusion-migration boundary layer.

    Parameters
    ----------
    n_points:
        The number of grid points (including the surface and the bulk).
    thickness:
        The boundary-layer thickness ``L`` (m).
    species:
        The ordered species names.
    diffusivities:
        The diffusivity ``D_i`` (m^2/s) of each species.
    charges:
        The charge number ``z_i`` of each species (e.g. CO2: 0, HCO3-: -1,
        CO3^2-: -2, OH-: -1).
    bulk_concentrations:
        The bulk concentration ``c_i^bulk`` (mol/m^3) of each species.
    temperature_k:
        The temperature (K).
    potential_drop:
        The potential drop across the layer (V). A non-zero value drives the
        migration term (``dV/dx = potential_drop / L``). Defaults to 0 (pure
        diffusion).

    Raises
    ------
    ValueError
        If the lengths of ``species`` / ``diffusivities`` / ``charges`` /
        ``bulk_concentrations`` do not match, or ``n_points < 2``.
    """

    n_points: int
    thickness: float
    species: tuple[str, ...]
    diffusivities: tuple[float, ...]
    charges: tuple[float, ...]
    bulk_concentrations: tuple[float, ...]
    temperature_k: float
    potential_drop: float = 0.0
    bulk_mass_transfer_coefficients: tuple[float, ...] | None = None
    reaction_source: Callable[[jax.Array], jax.Array] | None = None

    def __post_init__(self) -> None:
        n_species = len(self.species)
        if self.n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {self.n_points}")
        if self.thickness <= 0.0:
            raise ValueError(f"thickness must be positive, got {self.thickness}")
        for name, value in (
            ("diffusivities", self.diffusivities),
            ("charges", self.charges),
            ("bulk_concentrations", self.bulk_concentrations),
        ):
            if len(value) != n_species:
                raise ValueError(f"{name} must have length {n_species}, got {len(value)}")
        if any(value <= 0.0 for value in self.diffusivities):
            raise ValueError("diffusivities must be positive")
        if any(value < 0.0 for value in self.bulk_concentrations):
            raise ValueError("bulk_concentrations must be non-negative")
        if self.temperature_k <= 0.0:
            raise ValueError("temperature_k must be positive")
        if self.bulk_mass_transfer_coefficients is not None:
            if len(self.bulk_mass_transfer_coefficients) != n_species:
                raise ValueError(
                    "bulk_mass_transfer_coefficients must match species length "
                    f"{n_species}, got {len(self.bulk_mass_transfer_coefficients)}"
                )
            if any(value < 0.0 for value in self.bulk_mass_transfer_coefficients):
                raise ValueError("bulk_mass_transfer_coefficients must be non-negative")

    @property
    def dx(self) -> float:
        """The grid spacing (m)."""
        return self.thickness / (self.n_points - 1)

    @property
    def n_species(self) -> int:
        return len(self.species)

    def grid(self) -> jax.Array:
        """The 1D grid (m), from the surface (0) to the bulk (L)."""
        return jnp.linspace(0.0, self.thickness, self.n_points)

    def initial_concentrations(self) -> jax.Array:
        """The initial concentration profile (the bulk value everywhere)."""
        bulk = jnp.asarray(self.bulk_concentrations, dtype=float)
        return jnp.tile(bulk[None, :], (self.n_points, 1))

    def _potential_gradient(self) -> float:
        """The (prescribed) potential gradient dV/dx (V/m)."""
        return self.potential_drop / self.thickness

    def source_terms(
        self,
        concentrations: jax.Array,
        *,
        surface_fluxes: jax.Array,
    ) -> jax.Array:
        """The concentration ODE ``dc_i/dt`` (the Nernst-Planck source terms).

        Parameters
        ----------
        concentrations:
            The concentration profile, shape ``(n_points, n_species)``.
        surface_fluxes:
            The surface flux (mol/m^2/s) of each species, shape ``(n_species,)``.
            A positive flux is consumption at the surface (the Faradaic current).

        Returns
        -------
        jax.Array
            The source terms, shape ``(n_points, n_species)``. The bulk point is
            held at the bulk concentration (zero source).
        """
        concentrations = jnp.asarray(concentrations, dtype=float)
        surface_fluxes = jnp.asarray(surface_fluxes, dtype=float)
        expected_shape = (self.n_points, self.n_species)
        if concentrations.shape != expected_shape:
            raise ValueError(
                f"concentrations must have shape {expected_shape}, got {concentrations.shape}"
            )
        if surface_fluxes.shape != (self.n_species,):
            raise ValueError(
                f"surface_fluxes must have shape {(self.n_species,)}, "
                f"got {surface_fluxes.shape}"
            )

        dx = self.dx
        diffusivities = jnp.asarray(self.diffusivities, dtype=float)
        charges = jnp.asarray(self.charges, dtype=float)
        migration_coefficient = (
            charges
            * diffusivities
            * _FARADAY_C_PER_MOL
            / (_GAS_CONSTANT_J_PER_MOL_K * self.temperature_k)
        )
        bulk_conc = jnp.asarray(self.bulk_concentrations, dtype=float)
        bulk_km = (
            None
            if self.bulk_mass_transfer_coefficients is None
            else jnp.asarray(self.bulk_mass_transfer_coefficients, dtype=float)
        )
        return _compute_boundary_layer_source_terms(
            concentrations,
            dx=dx,
            diffusivities=diffusivities,
            migration_coeff=migration_coefficient,
            potential_gradient=self._potential_gradient(),
            surface_fluxes=surface_fluxes,
            bulk_concentrations=bulk_conc,
            bulk_mass_transfer_coefficients=bulk_km,
            reaction_source=self.reaction_source,
        )

    def integrate(
        self,
        *,
        final_time: float,
        num_points: int,
        surface_fluxes: jax.Array | Sequence[float],
        initial_concentrations: jax.Array | None = None,
        solver: Literal["implicit", "explicit"] = "implicit",
    ) -> BoundaryLayerSolution:
        """Integrate the boundary-layer ODE.

        Parameters
        ----------
        final_time:
            The total integration time (s).
        num_points:
            The number of time samples.
        surface_fluxes:
            The (constant) surface flux (mol/m^2/s) of each species.
        initial_concentrations:
            The initial concentration profile (defaults to the bulk value).
        solver:
            ``"implicit"`` (default, stiff ``Kvaerno5`` — avoids diffusive
            CFL step limits) or ``"explicit"`` (``Dopri5``).

        Returns
        -------
        BoundaryLayerSolution
        """
        if solver not in {"implicit", "explicit"}:
            raise ValueError(f"solver must be 'implicit' or 'explicit', got {solver!r}")
        if final_time <= 0.0:
            raise ValueError("final_time must be positive")
        if num_points < 2:
            raise ValueError("num_points must be at least 2")
        fluxes = jnp.asarray(surface_fluxes, dtype=float)
        if fluxes.shape != (self.n_species,):
            raise ValueError(
                f"surface_fluxes must have shape {(self.n_species,)}, got {fluxes.shape}"
            )
        y0 = (
            initial_concentrations
            if initial_concentrations is not None
            else self.initial_concentrations()
        )
        y0 = jnp.asarray(y0, dtype=float)
        if y0.shape != (self.n_points, self.n_species):
            raise ValueError(
                "initial_concentrations must have shape "
                f"{(self.n_points, self.n_species)}, got {y0.shape}"
            )
        if not bool(jnp.all(jnp.isfinite(y0))):
            raise ValueError("initial_concentrations must be finite")
        if bool(jnp.any(y0 < 0.0)):
            raise ValueError("initial_concentrations must be non-negative")
        if not bool(jnp.all(jnp.isfinite(fluxes))):
            raise ValueError("surface_fluxes must be finite")
        initial_source = self.source_terms(y0, surface_fluxes=fluxes)
        if bool(jnp.any((y0 <= 0.0) & (initial_source < 0.0))):
            raise ValueError(
                "prescribed surface_fluxes are infeasible for the initial concentrations"
            )
        y0_flat = jnp.reshape(y0, (-1,))

        times = jnp.linspace(0.0, float(final_time), int(num_points))
        diffusivities_arr = jnp.asarray(self.diffusivities, dtype=float)
        charges_arr = jnp.asarray(self.charges, dtype=float)
        migration_coeff = (
            charges_arr
            * diffusivities_arr
            * _FARADAY_C_PER_MOL
            / (_GAS_CONSTANT_J_PER_MOL_K * self.temperature_k)
        )
        max_diffusivity = max(self.diffusivities)
        cfl_dt = self.dx**2 / (2.0 * max_diffusivity)
        if solver == "explicit":
            dt0 = min(float(final_time) / max(num_points - 1, 1), 0.1 * cfl_dt)
        else:
            dt0 = min(float(final_time) / max(num_points - 1, 1), max(1.0e-5, 5.0 * cfl_dt))

        has_robin = self.bulk_mass_transfer_coefficients is not None
        bulk_conc_arr = jnp.asarray(self.bulk_concentrations, dtype=float)
        bulk_km_arr = (
            jnp.asarray(self.bulk_mass_transfer_coefficients, dtype=float)
            if has_robin
            else jnp.zeros((self.n_species,), dtype=float)
        )
        jitted_solve = _get_jitted_boundary_layer_solver(
            self.n_points,
            self.n_species,
            int(num_points),
            solver,
            has_robin=has_robin,
            reaction_source=self.reaction_source,
        )
        profiles = jitted_solve(
            y0_flat,
            jnp.asarray(final_time, dtype=float),
            jnp.asarray(dt0, dtype=float),
            times,
            (
                jnp.asarray(self.dx, dtype=float),
                diffusivities_arr,
                migration_coeff,
                jnp.asarray(self._potential_gradient(), dtype=float),
                fluxes,
                bulk_conc_arr,
                bulk_km_arr,
            ),
        )
        if not bool(jnp.all(jnp.isfinite(profiles))):
            raise RuntimeError("boundary-layer integration produced non-finite concentrations")
        concentration_scale = max(
            1.0,
            float(jnp.max(y0)),
            max(self.bulk_concentrations, default=0.0),
        )
        negative_tolerance = 64.0 * float(jnp.finfo(profiles.dtype).eps) * concentration_scale
        if bool(jnp.any(profiles < -negative_tolerance)):
            raise ValueError(
                "prescribed surface_fluxes depleted a concentration below zero; "
                "reduce the flux or integration interval"
            )
        profiles = jnp.maximum(profiles, 0.0)
        return BoundaryLayerSolution(
            times=times,
            concentrations=profiles,
            grid=self.grid(),
            species=tuple(self.species),
        )

    def solve_steady_state(
        self,
        *,
        surface_fluxes: jax.Array | Sequence[float],
        initial_concentrations: jax.Array | None = None,
        tolerance: float = 1.0e-10,
        max_iterations: int = 64,
        warmup_time_s: float | None = None,
        surface_supply_conductances: jax.Array | Sequence[float] | None = None,
        surface_supply_concentrations: jax.Array | Sequence[float] | None = None,
    ) -> BoundaryLayerSteadySolution:
        """Solve the steady-state 1D Nernst-Planck boundary value problem."""
        fluxes = jnp.asarray(surface_fluxes, dtype=float)
        if fluxes.shape != (self.n_species,):
            raise ValueError(
                f"surface_fluxes must have shape {(self.n_species,)}, got {fluxes.shape}"
            )
        guess = (
            self.initial_concentrations()
            if initial_concentrations is None
            else jnp.asarray(initial_concentrations, dtype=float)
        )
        if guess.shape != (self.n_points, self.n_species):
            raise ValueError(
                f"initial_concentrations must have shape {(self.n_points, self.n_species)}, "
                f"got {guess.shape}"
            )
        if warmup_time_s is not None and warmup_time_s > 0.0:
            guess = self.integrate(
                final_time=float(warmup_time_s),
                num_points=2,
                surface_fluxes=fluxes,
                initial_concentrations=guess,
            ).concentrations[-1]

        bulk_conc = jnp.asarray(self.bulk_concentrations, dtype=float)
        has_robin = self.bulk_mass_transfer_coefficients is not None
        bulk_km = (
            jnp.asarray(self.bulk_mass_transfer_coefficients, dtype=float)
            if has_robin
            else jnp.zeros((self.n_species,), dtype=float)
        )
        if (surface_supply_conductances is None) != (surface_supply_concentrations is None):
            raise ValueError(
                "surface_supply_conductances and surface_supply_concentrations must be set together"
            )
        has_surface_supply = (
            surface_supply_conductances is not None and surface_supply_concentrations is not None
        )
        sup_k_arr = (
            jnp.asarray(surface_supply_conductances, dtype=float)
            if has_surface_supply
            else jnp.zeros((self.n_species,), dtype=float)
        )
        sup_c_arr = (
            jnp.asarray(surface_supply_concentrations, dtype=float)
            if has_surface_supply
            else jnp.zeros((self.n_species,), dtype=float)
        )
        if has_surface_supply and (
            sup_k_arr.shape != (self.n_species,) or sup_c_arr.shape != (self.n_species,)
        ):
            raise ValueError(f"surface supply arrays must have shape {(self.n_species,)}")
        diff_arr = jnp.asarray(self.diffusivities, dtype=float)
        mig_arr = (
            jnp.asarray(self.charges, dtype=float)
            * diff_arr
            * _FARADAY_C_PER_MOL
            / (_GAS_CONSTANT_J_PER_MOL_K * self.temperature_k)
        )
        dx = float(self.dx)
        pot_grad = self._potential_gradient()
        rxn_src = self.reaction_source
        ss_key = (
            self.n_points,
            self.n_species,
            has_robin,
            has_surface_supply,
            identity_token(rxn_src) if rxn_src is not None else None,
            int(max_iterations),
            float(tolerance),
        )
        get_rxn_ss = weak_object_accessor(rxn_src) if rxn_src is not None else None
        rxn_callable = (lambda c: get_rxn_ss()(c)) if get_rxn_ss is not None else None
        ss_solver = _BL_SS_CACHE.get(ss_key)
        if ss_solver is None:
            tol_arr = jnp.asarray(float(tolerance), dtype=float)
            max_iters_arr = jnp.asarray(int(max_iterations), dtype=jnp.int32)
            scales = jnp.asarray([0.5**k for k in range(12)], dtype=float)
            n_pts = self.n_points
            n_sp = self.n_species

            @jax.jit
            def _solve_ss_cached(
                y_in: jax.Array,
                dx_in: jax.Array,
                diff_in: jax.Array,
                mig_in: jax.Array,
                pg_in: jax.Array,
                flux_in: jax.Array,
                bulk_c_in: jax.Array,
                bulk_km_in: jax.Array,
                sup_k_in: jax.Array,
                sup_c_in: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                def res_flat(y_flat: jax.Array) -> jax.Array:
                    conc = jnp.reshape(y_flat, (n_pts, n_sp))
                    rhs = _compute_boundary_layer_source_terms(
                        conc,
                        dx=dx_in,
                        diffusivities=diff_in,
                        migration_coeff=mig_in,
                        potential_gradient=pg_in,
                        surface_fluxes=flux_in,
                        bulk_concentrations=bulk_c_in if has_robin else None,
                        bulk_mass_transfer_coefficients=bulk_km_in if has_robin else None,
                        reaction_source=rxn_callable,
                        surface_supply_conductances=sup_k_in if has_surface_supply else None,
                        surface_supply_concentrations=sup_c_in if has_surface_supply else None,
                    )
                    if not has_robin:
                        rhs = jnp.concatenate(
                            [rhs[:-1], (conc[-1] - bulk_c_in)[None, :]],
                            axis=0,
                        )
                    return jnp.reshape(rhs, (-1,))

                y0_f = y_in
                if not has_robin:
                    y0_mat = jnp.reshape(y0_f, (n_pts, n_sp))
                    y0_f = jnp.reshape(
                        jnp.concatenate([y0_mat[:-1], bulk_c_in[None, :]], axis=0),
                        (-1,),
                    )
                r0 = res_flat(y0_f)
                n0 = jnp.linalg.norm(r0)
                conv0 = jnp.isfinite(n0) & (n0 <= tol_arr)

                def _cond(carry: tuple[Any, ...]) -> jax.Array:
                    it, _y, _n, conv = carry
                    return cast(jax.Array, (it < max_iters_arr) & (~conv))

                def _body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                    it, y_c, cur_n, _ = carry
                    r = res_flat(y_c)
                    jac = jax.jacfwd(res_flat)(y_c)
                    step = jnp.linalg.solve(jac, -r)
                    step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

                    def _eval_scale(a: jax.Array) -> tuple[jax.Array, jax.Array]:
                        cand = jnp.maximum(y_c + a * step, 0.0)
                        cn = jnp.linalg.norm(res_flat(cand))
                        ok = jnp.isfinite(cn) & (cn < cur_n)
                        return cand, jnp.where(ok, cn, jnp.inf)

                    cands, cnorms = jax.vmap(_eval_scale)(scales)
                    ok_mask = jnp.isfinite(cnorms)
                    first_ok = jnp.argmax(ok_mask)
                    fallback_cand = jnp.maximum(y_c + scales[-1] * step, 0.0)
                    fallback_norm = jnp.linalg.norm(res_flat(fallback_cand))
                    acc = jnp.any(ok_mask)
                    ny = jnp.where(acc, cands[first_ok], fallback_cand)
                    nn = jnp.where(acc, cnorms[first_ok], fallback_norm)
                    return it + 1, ny, nn, jnp.isfinite(nn) & (nn <= tol_arr)

                _, y_sol, n_sol, conv_sol = jax.lax.while_loop(
                    _cond,
                    _body,
                    (jnp.asarray(0, dtype=jnp.int32), y0_f, n0, conv0),
                )
                return y_sol, n_sol, conv_sol

            _BL_SS_CACHE.set(ss_key, _solve_ss_cached, tracked_objects=(rxn_src,))
            ss_solver = _solve_ss_cached

        y = jnp.reshape(guess, (-1,))
        args_ss = (
            jnp.asarray(dx, dtype=float),
            diff_arr,
            mig_arr,
            jnp.asarray(pot_grad, dtype=float),
            fluxes,
            bulk_conc,
            bulk_km,
            sup_k_arr,
            sup_c_arr,
        )
        y_sol, norm_jax, conv_jax = ss_solver(y, *args_ss)
        norm = float(norm_jax)
        converged = bool(conv_jax)
        if not converged and rxn_src is not None:
            log_solver = _BL_LOG_SS_CACHE.get(ss_key)
            if log_solver is None:
                n_pts = self.n_points
                n_sp = self.n_species
                n_tot = n_pts * n_sp
                tol_arr = jnp.asarray(float(tolerance), dtype=float)
                max_iters_arr = jnp.asarray(max(int(max_iterations), 80), dtype=jnp.int32)
                log_alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02), dtype=float)
                eye_n = jnp.eye(n_tot, dtype=float)

                @jax.jit
                def _solve_log_ss(
                    y_in: jax.Array,
                    dx_in: jax.Array,
                    diff_in: jax.Array,
                    mig_in: jax.Array,
                    pg_in: jax.Array,
                    flux_in: jax.Array,
                    bulk_c_in: jax.Array,
                    bulk_km_in: jax.Array,
                    sup_k_in: jax.Array,
                    sup_c_in: jax.Array,
                ) -> tuple[jax.Array, jax.Array, jax.Array]:
                    def res_z(z_vec: jax.Array) -> jax.Array:
                        c = jnp.reshape(jnp.exp(jnp.clip(z_vec, -50.0, 20.0)), (n_pts, n_sp))
                        rhs = _compute_boundary_layer_source_terms(
                            c,
                            dx=dx_in,
                            diffusivities=diff_in,
                            migration_coeff=mig_in,
                            potential_gradient=pg_in,
                            surface_fluxes=flux_in,
                            bulk_concentrations=bulk_c_in if has_robin else None,
                            bulk_mass_transfer_coefficients=bulk_km_in if has_robin else None,
                            reaction_source=rxn_callable,
                            surface_supply_conductances=sup_k_in if has_surface_supply else None,
                            surface_supply_concentrations=sup_c_in if has_surface_supply else None,
                        )
                        if not has_robin:
                            rhs = jnp.concatenate(
                                [rhs[:-1], (c[-1] - bulk_c_in)[None, :]],
                                axis=0,
                            )
                        return jnp.reshape(rhs, (-1,))

                    z0 = jnp.log(jnp.maximum(y_in, 1.0e-18))
                    r0 = res_z(z0)
                    n0 = jnp.linalg.norm(r0)

                    def _lcond(carry: tuple[Any, ...]) -> jax.Array:
                        return cast(jax.Array, (carry[0] < max_iters_arr) & (~carry[5]))

                    def _lbody(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                        it, z_c, r_c, cur_n, dt_c, _ = carry
                        jac = jax.jacfwd(res_z)(z_c)
                        step = jnp.linalg.solve(eye_n / dt_c - jac, r_c)
                        step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
                        z_cap = jnp.clip(
                            4.0 / jnp.maximum(jnp.max(jnp.abs(step)), 1.0e-12), 1.0e-6, 1.0
                        )
                        cands = z_cap * log_alphas

                        def _ev(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                            zz = z_c + a * step
                            rr = res_z(zz)
                            nn = jnp.linalg.norm(rr)
                            return zz, rr, jnp.where(jnp.isfinite(nn), nn, jnp.inf)

                        zs, rs, ns = jax.vmap(_ev)(cands)
                        best = jnp.argmin(ns)
                        imp = ns[best] < cur_n
                        nz = jnp.where(imp, zs[best], z_c)
                        nr = jnp.where(imp, rs[best], r_c)
                        nn = jnp.where(imp, ns[best], cur_n)
                        ndt = jnp.where(
                            imp,
                            jnp.clip(dt_c * 10.0, 1.0e-6, 1.0e14),
                            jnp.maximum(dt_c * 0.1, 1.0e-6),
                        )
                        return it + 1, nz, nr, nn, ndt, jnp.isfinite(nn) & (nn <= tol_arr)

                    _, z_sol, _, n_sol, _, conv_log = jax.lax.while_loop(
                        _lcond,
                        _lbody,
                        (
                            jnp.asarray(0, dtype=jnp.int32),
                            z0,
                            r0,
                            n0,
                            jnp.asarray(1.0e12, dtype=float),
                            jnp.isfinite(n0) & (n0 <= tol_arr),
                        ),
                    )
                    return jnp.exp(jnp.clip(z_sol, -50.0, 20.0)), n_sol, conv_log

                _BL_LOG_SS_CACHE.set(ss_key, _solve_log_ss, tracked_objects=(rxn_src,))
                log_solver = _solve_log_ss

            y_sol_l, norm_l, conv_l = log_solver(y, *args_ss)
            if bool(conv_l) or (math.isfinite(float(norm_l)) and float(norm_l) < norm):
                y_sol, norm, converged = y_sol_l, float(norm_l), bool(conv_l)

        if not converged and warmup_time_s is None and rxn_src is not None:
            tau = self.thickness**2 / max(min(self.diffusivities), 1.0e-15)
            warm_guess = self.integrate(
                final_time=max(float(tau) * 5.0, 1.0e-3),
                num_points=2,
                surface_fluxes=fluxes,
                initial_concentrations=guess,
            ).concentrations[-1]
            y_sol2, norm2, conv2 = ss_solver(jnp.reshape(warm_guess, (-1,)), *args_ss)
            if bool(conv2) or float(norm2) < norm:
                y_sol, norm, converged = y_sol2, float(norm2), bool(conv2)

        conc_sol = jnp.reshape(y_sol, (self.n_points, self.n_species))
        return BoundaryLayerSteadySolution(
            concentrations=conc_sol,
            grid=self.grid(),
            species=tuple(self.species),
            surface_fluxes=fluxes,
            residual_norm=float(norm),
            converged=bool(converged),
        )


@dataclass(frozen=True)
class HomogeneousReactionRule:
    """Reversible or irreversible elementary homogeneous bulk reaction."""

    reactants: tuple[tuple[str, int], ...]
    products: tuple[tuple[str, int], ...]
    kf: float
    kr: float = 0.0


def make_homogeneous_reaction_source(
    species: Sequence[str],
    rules: Sequence[HomogeneousReactionRule],
) -> Callable[[jax.Array], jax.Array]:
    """Build a pure-JAX homogeneous volumetric source function ``(n_pts, n_sp) -> (n_pts, n_sp)``."""
    sp_to_idx = {str(name): idx for idx, name in enumerate(species)}
    n_sp = len(species)
    n_rxn = len(rules)
    react_mat = jnp.zeros((n_rxn, n_sp), dtype=float)
    prod_mat = jnp.zeros((n_rxn, n_sp), dtype=float)
    kfs = []
    krs = []
    for r_idx, rule in enumerate(rules):
        kfs.append(float(rule.kf))
        krs.append(float(rule.kr))
        for sp_name, stoich in rule.reactants:
            if sp_name not in sp_to_idx:
                raise ValueError(f"unknown species {sp_name!r} in homogeneous reaction rule")
            react_mat = react_mat.at[r_idx, sp_to_idx[sp_name]].add(float(stoich))
        for sp_name, stoich in rule.products:
            if sp_name not in sp_to_idx:
                raise ValueError(f"unknown species {sp_name!r} in homogeneous reaction rule")
            prod_mat = prod_mat.at[r_idx, sp_to_idx[sp_name]].add(float(stoich))
    nu_net = prod_mat - react_mat
    kf_arr = jnp.asarray(kfs, dtype=float)
    kr_arr = jnp.asarray(krs, dtype=float)

    def _source(conc: jax.Array) -> jax.Array:
        safe_c = jnp.maximum(conc, 0.0)
        # Keep exponents >= 1.0 in jnp.power so jacfwd never differentiates c**0 -> NaN.
        fwd_factors = jnp.where(
            react_mat[None, :, :] > 0.0,
            jnp.power(safe_c[:, None, :], jnp.maximum(react_mat[None, :, :], 1.0)),
            1.0,
        )
        rev_factors = jnp.where(
            prod_mat[None, :, :] > 0.0,
            jnp.power(safe_c[:, None, :], jnp.maximum(prod_mat[None, :, :], 1.0)),
            1.0,
        )
        rates = kf_arr[None, :] * jnp.prod(fwd_factors, axis=2) - kr_arr[None, :] * jnp.prod(
            rev_factors, axis=2
        )
        return rates @ nu_net

    return _source


@dataclass(frozen=True)
class BoundaryLayerSteadySolution:
    """Steady-state solution of the 1D Nernst-Planck boundary layer."""

    concentrations: jax.Array
    grid: jax.Array
    species: tuple[str, ...]
    surface_fluxes: jax.Array
    residual_norm: float
    converged: bool

    def surface_concentration(self) -> jax.Array:
        return self.concentrations[0, :]

    def bulk_concentration(self) -> jax.Array:
        return self.concentrations[-1, :]


@dataclass(frozen=True)
class BoundaryLayerSolution:
    """The solution of the 1D boundary-layer ODE."""

    times: jax.Array
    concentrations: jax.Array  # (n_time, n_points, n_species)
    grid: jax.Array  # (n_points,)
    species: tuple[str, ...]

    def surface_concentration(self, time_index: int) -> jax.Array:
        """The concentration at the surface (x=0) at a given time index."""
        return self.concentrations[time_index, 0, :]

    def bulk_concentration(self, time_index: int) -> jax.Array:
        """The concentration at the bulk (x=L) at a given time index."""
        return self.concentrations[time_index, -1, :]
