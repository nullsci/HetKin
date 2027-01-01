"""Compatibility compiler from StudyDefinition to a coupled runtime envelope."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters
from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.components import (
    PhysicsComponent,
    RuntimeContext,
    RuntimeControls,
    RuntimeParameters,
    StateInputScope,
    StateSpec,
)
from hetkin.core.electrochem_kinetics import (
    KINETICS_MODEL_BUTLER_VOLMER,
    double_layer_stark_shift,
    kinetics_model_code,
)
from hetkin.core.units import FARADAY, K_B_EV, LN_10
from hetkin.design import WaveformConstraints
from hetkin.inference import ParameterCategory, ParameterSpec, ParameterTransform, TransformKind
from hetkin.meanfield import MicrokineticModel
from hetkin.observations import ObservationModel, create_observation_model
from hetkin.schema import (
    ConditionSet,
    DesignObjective,
    ParameterValue,
    ProblemDefinition,
    StudyDefinition,
)
from hetkin.schema.serde import load_problem_definition_path

from .compiler import CompiledLatticeProblem, CompiledMeanfieldProblem, compile_problem
from .runtime_graph import CompiledRuntimeGraph

CompiledPhysicalProblem = CompiledMeanfieldProblem | CompiledLatticeProblem

# Bounded cache of the per-component implicit iR-drop solvers (one custom_jvp
# primitive per component instead of one per ODE right-hand-side trace).
_IR_DROP_SOLVER_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=32)
_IR_DROP_MAX_ITERATIONS = 64


def _get_algebraic_ir_drop_solver(
    component: Any,
) -> Callable[..., jax.Array]:
    """Build (once per component) the algebraic iR-drop solve with an IFT jvp rule.

    The relation ``g(U_int) = U_int - U_app + R_u j_F(U_int) = 0`` is solved
    inside the ODE right-hand side with a bounded Newton ``jax.lax.while_loop``
    iterated to a potential tolerance.  ``jax.custom_jvp`` attaches the
    one-dimensional implicit-function-theorem derivative
    ``dU_int = -(dg/dx) / (dg/dU_int) dx``, so transient differentiation never
    unrolls the Newton loop (same pattern as
    ``meanfield.mass_transfer._get_interfacial_pressure_solver``).
    """

    key = identity_token(component)
    cached = _IR_DROP_SOLVER_CACHE.get(key)
    if cached is not None:
        return cast(Callable[..., jax.Array], cached)
    get_component = weak_object_accessor(component)
    n_vec = jnp.zeros((0,), dtype=float)
    if component.electrons_transferred_vector is not None:
        n_vec = jnp.asarray(component.electrons_transferred_vector, dtype=float)
    site_d = float(component.site_density_mol_m2)
    frumkin_ohp = (
        bool(component.boundary_layer_frumkin) and component.boundary_layer_ohp_fn is not None
    )

    def _current_density(
        u_int: jax.Array,
        global_state: jax.Array,
        runtime: ThermoKineticParameters,
        temperature: Any,
        ph: Any,
        gas_partial_pressures: Any,
    ) -> jax.Array:
        comp = get_component()
        u_eff_k = u_int
        bl_conc = comp._boundary_layer_surface_conc(global_state)
        if frumkin_ohp and bl_conc is not None:
            u_eff_k = u_int - comp.boundary_layer_ohp_fn(bl_conc, u_int)
        rt = comp._apply_potential_to_runtime(
            runtime, potential=u_eff_k, ph=ph, temperature=temperature
        )
        rates = comp._effective_net_rates(
            global_state,
            runtime=rt,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        return cast(jax.Array, -FARADAY * site_d * jnp.sum(n_vec * rates))

    def _residual(
        u_int: jax.Array,
        u_app: jax.Array,
        global_state: jax.Array,
        runtime: ThermoKineticParameters,
        temperature: Any,
        ph: Any,
        gas_partial_pressures: Any,
        r_u: float,
    ) -> jax.Array:
        j_f = _current_density(u_int, global_state, runtime, temperature, ph, gas_partial_pressures)
        return cast(jax.Array, u_int - u_app + r_u * j_f)

    @jax.custom_jvp
    def _solve_ir_drop(
        u_app: jax.Array,
        global_state: jax.Array,
        runtime: ThermoKineticParameters,
        temperature: Any,
        ph: Any,
        gas_partial_pressures: Any,
        r_u: float,
    ) -> jax.Array:
        def _res_u(u_int: jax.Array) -> jax.Array:
            return _residual(
                u_int, u_app, global_state, runtime, temperature, ph, gas_partial_pressures, r_u
            )

        f0 = _res_u(u_app)
        tol = jnp.maximum(1.0e-11, 1.0e-10 * jnp.maximum(jnp.abs(u_app), 1.0))

        def _converged(carry: tuple[Any, ...]) -> jax.Array:
            it, _u, f = carry
            return cast(jax.Array, (it < _IR_DROP_MAX_ITERATIONS) & (jnp.abs(f) > tol))

        def _newton(carry: tuple[Any, ...]) -> tuple[Any, ...]:
            it, u_cur, f_cur = carry
            _, grad_u = jax.value_and_grad(_res_u)(u_cur)
            safe_grad = jnp.where(jnp.abs(grad_u) > 1.0e-12, grad_u, 1.0)
            step = jnp.clip(f_cur / safe_grad, -0.5, 0.5)
            u_next = u_cur - step
            return it + 1, u_next, _res_u(u_next)

        _it, u_sol, _f = jax.lax.while_loop(
            _converged,
            _newton,
            (jnp.asarray(0, dtype=jnp.int32), u_app, f0),
        )
        return cast(jax.Array, u_sol)

    @_solve_ir_drop.defjvp
    def _solve_ir_drop_jvp(
        primals: tuple[Any, ...], tangents: tuple[Any, ...]
    ) -> tuple[jax.Array, jax.Array]:
        u_app, global_state, runtime, temperature, ph, gas_partial_pressures, r_u = primals
        u_int = _solve_ir_drop(
            u_app, global_state, runtime, temperature, ph, gas_partial_pressures, r_u
        )
        dg_du = jax.grad(
            lambda u_in: _residual(
                u_in,
                u_app,
                global_state,
                runtime,
                temperature,
                ph,
                gas_partial_pressures,
                r_u,
            )
        )(u_int)

        def _zero_safe_leaf(primal: Any, tangent: Any) -> Any:
            primal_arr = jnp.asarray(primal)
            if not jnp.issubdtype(primal_arr.dtype, jnp.floating):
                # Integer/bool leaves are never differentiated, but JAX may
                # materialize their tangents as zero arrays in the primal dtype;
                # jax.jvp requires float0 tangents for them.
                return jnp.zeros(primal_arr.shape, dtype=jax.float0)
            if type(tangent).__name__ in {"Zero", "SymbolicZero"} or (
                hasattr(tangent, "dtype") and tangent.dtype == jax.float0
            ):
                return jnp.zeros_like(primal_arr)
            return tangent

        # Flatten to leaves before the jvp: rebuilding tangent pytrees through
        # ``tree_unflatten`` would round-trip ThermoKineticParameters (whose
        # ``__post_init__`` re-materializes float0 tangents as bool arrays),
        # which jax.jvp then rejects.
        flat_primals, args_treedef = jax.tree_util.tree_flatten(primals)
        safe_flat = list(
            _zero_safe_leaf(primal_leaf, tangent_leaf)
            for primal_leaf, tangent_leaf in zip(
                flat_primals, jax.tree_util.tree_leaves(tangents), strict=True
            )
        )

        def _g_flat(*flat_args: Any) -> jax.Array:
            args = jax.tree_util.tree_unflatten(args_treedef, list(flat_args))
            return _residual(u_int, *args)

        _zero, r_dot = jax.jvp(_g_flat, flat_primals, safe_flat)
        # The rule must stay transpose-friendly *and linear in the tangents*
        # (the ODE solvers differentiate it in reverse mode), so the tangent
        # path uses only primal-derived guards: ``safe_den`` floors |dg/dU_int|
        # away from zero via sign/magnitude (transposeable maximum/sign) and no
        # select or value-dependent guard appears in the tangent computation.
        safe_den = jnp.sign(dg_du) * jnp.maximum(jnp.abs(dg_du), 1.0e-12)
        u_dot = -r_dot / safe_den
        return u_int, cast(jax.Array, u_dot)

    _IR_DROP_SOLVER_CACHE.set(key, _solve_ir_drop, tracked_objects=(component,))
    return _solve_ir_drop


@dataclass(frozen=True, slots=True)
class CompiledObservationChannel:
    """Named observation model plus the immutable channel schema that configured it."""

    name: str
    model: ObservationModel
    observable: str
    measurement_times_s: tuple[float, ...]
    spec: Any = None


@dataclass(frozen=True, slots=True)
class CompiledInferenceParameter:
    """Validated runtime parameter transform with its prior and schema annotations."""

    value: ParameterValue
    spec: ParameterSpec
    inference_spec: object

    @property
    def prior(self) -> object | None:
        return getattr(self.inference_spec, "prior", None) or self.value.distribution

    @property
    def options(self) -> dict[str, object]:
        return dict(getattr(self.inference_spec, "options", {}))


@dataclass(frozen=True, slots=True)
class CompiledInferenceRequest:
    """Execution-independent inference request produced by ``compile_study``."""

    method: str
    parameters: dict[str, CompiledInferenceParameter]
    observation_channels: tuple[str, ...]
    seed: int | None
    options: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompiledDesignRequest:
    """Execution-independent active-design request with validated constraints."""

    objective: DesignObjective
    variables: tuple[object, ...]
    protocol_refs: tuple[str, ...]
    n_experiments: int
    batch_bo: bool
    waveform_constraints: WaveformConstraints | None
    seed: int | None
    options: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompiledMeanfieldPhysicsComponent:
    """Runtime-graph adapter for the compiled mean-field coverage ODE."""

    model: MicrokineticModel
    runtime_parameters: ThermoKineticParameters
    initial_coverages: jax.Array
    # Per-reaction alpha*n_e for forward and (1 - alpha)*n_e for reverse potential
    # protocols (delta form relative to baked_potential_v).
    electrochem_shift_vector: jax.Array | None = None
    electrochem_complement_shift_vector: jax.Array | None = None
    baked_potential_v: float = 0.0
    electrons_transferred_vector: jax.Array | None = None
    site_density_mol_m2: float = 2.49e-5
    meanfield_slice_start: int = 0
    active_phase_global_index: int | None = None
    active_reaction_mask: jax.Array | None = None
    state_input_scope: StateInputScope = "local"
    protons_transferred_vector: jax.Array | None = None
    symmetry_factor_vector: jax.Array | None = None
    kinetics_mode_vector: jax.Array | None = None
    baked_ph: float = 0.0
    baked_temperature_k: float = 298.15
    double_layer_dipole_vector: jax.Array | None = None
    double_layer_polarizability_vector: jax.Array | None = None
    double_layer_pzc_vector: jax.Array | None = None
    double_layer_thickness_vector: jax.Array | None = None
    ts_stark_dipole_vector: jax.Array | None = None
    ts_stark_polarizability_vector: jax.Array | None = None
    ts_stark_pzc_vector: jax.Array | None = None
    ts_stark_thickness_vector: jax.Array | None = None
    uncompensated_resistance_ohm_m2: float = 0.0
    double_layer_capacitance_f_m2: float = 0.0
    boundary_layer_slice: tuple[int, int, int] | None = None
    boundary_layer_ph_fn: Callable[[jax.Array], jax.Array | None] | None = None
    boundary_layer_ohp_fn: Callable[[jax.Array, Any], jax.Array] | None = None
    boundary_layer_species_map: tuple[tuple[int, int, float], ...] = ()
    boundary_layer_frumkin: bool = False
    boundary_layer_couple_ph: bool = True

    @property
    def tracks_interfacial_potential(self) -> bool:
        return (
            float(self.uncompensated_resistance_ohm_m2) > 0.0
            and float(self.double_layer_capacitance_f_m2) > 0.0
        )

    @classmethod
    def from_compiled(
        cls,
        compiled: CompiledMeanfieldProblem,
        *,
        study_metadata: Mapping[str, object] | None = None,
    ) -> CompiledMeanfieldPhysicsComponent:
        model = compiled.build_model()
        names = tuple(model.network.species_names[index] for index in model.adsorbate_indices)
        if not names:
            raise ValueError("mean-field runtime graph requires at least one adsorbate state")
        initial = jnp.asarray(
            [compiled.initial_surface_coverages.get(name, 0.0) for name in names],
            dtype=float,
        )
        n_rxns = len(model.network.reaction_labels)
        n_species = model.network.n_species
        shift = jnp.zeros(n_rxns, dtype=float)
        complement_shift = jnp.zeros(n_rxns, dtype=float)
        electrons_vec = jnp.zeros(n_rxns, dtype=float)
        protons_vec = jnp.zeros(n_rxns, dtype=float)
        beta_vec = jnp.full(n_rxns, 0.5, dtype=float)
        mode_vec = jnp.zeros(n_rxns, dtype=jnp.int32)
        ts_mu = jnp.zeros(n_rxns, dtype=float)
        ts_alpha = jnp.zeros(n_rxns, dtype=float)
        ts_pzc = jnp.zeros(n_rxns, dtype=float)
        ts_d = jnp.ones(n_rxns, dtype=float)
        dl_mu = jnp.zeros(n_species, dtype=float)
        dl_alpha = jnp.zeros(n_species, dtype=float)
        dl_pzc = jnp.zeros(n_species, dtype=float)
        dl_d = jnp.ones(n_species, dtype=float)
        has_dl = bool(compiled.definition.thermo.double_layer)
        has_ts_dl = False
        baked_potential = 0.0
        baked_ph = 0.0
        baked_temp = 298.15
        site_density = 2.49e-5
        definition = compiled.definition
        for kin in definition.thermo.reaction_kinetics:
            if kin.site_density_mol_m2 is not None:
                site_density = float(kin.site_density_mol_m2)
                break
        conditions = definition.conditions
        if isinstance(conditions, ConditionSet):
            baked_temp = float(conditions.temperature_k)
            baked_ph = float(conditions.ph or 0.0)
        if compiled.uses_electrochem:
            reaction_index = {
                name: index for index, name in enumerate(model.network.reaction_labels)
            }
            for adjustment in definition.thermo.electrochem:
                index = reaction_index.get(adjustment.reaction)
                if index is not None:
                    beta = float(adjustment.symmetry_factor)
                    n_e = float(adjustment.electrons_transferred)
                    n_h = float(adjustment.effective_protons_transferred)
                    shift = shift.at[index].set(beta * n_e)
                    complement_shift = complement_shift.at[index].set((1.0 - beta) * n_e)
                    electrons_vec = electrons_vec.at[index].set(n_e)
                    protons_vec = protons_vec.at[index].set(n_h)
                    beta_vec = beta_vec.at[index].set(beta)
                    mode_vec = mode_vec.at[index].set(
                        kinetics_model_code(adjustment.kinetics_model)
                    )
                    if (
                        adjustment.transition_state_dipole_debye != 0.0
                        or adjustment.transition_state_polarizability_debye_per_v != 0.0
                    ):
                        has_ts_dl = True
                    ts_mu = ts_mu.at[index].set(float(adjustment.transition_state_dipole_debye))
                    ts_alpha = ts_alpha.at[index].set(
                        float(adjustment.transition_state_polarizability_debye_per_v)
                    )
                    ts_pzc = ts_pzc.at[index].set(float(adjustment.pzc_v))
                    ts_d = ts_d.at[index].set(float(adjustment.double_layer_thickness_angstrom))
            if isinstance(conditions, ConditionSet):
                baked_potential = float(conditions.potential_v or 0.0)

        if has_dl:
            sp_index = {name: index for index, name in enumerate(model.network.species_names)}
            for corr in definition.thermo.double_layer:
                idx = sp_index.get(corr.species)
                if idx is not None:
                    dl_mu = dl_mu.at[idx].set(float(corr.dipole_debye))
                    dl_alpha = dl_alpha.at[idx].set(float(corr.polarizability_debye_per_v))
                    dl_pzc = dl_pzc.at[idx].set(float(corr.pzc_v))
                    dl_d = dl_d.at[idx].set(float(corr.double_layer_thickness_angstrom))

        ru_val, cdl_val = _extract_circuit_parameters(definition, study_metadata=study_metadata)
        return cls(
            model=model,
            runtime_parameters=compiled.build_runtime_parameters(),
            initial_coverages=initial,
            electrochem_shift_vector=shift,
            electrochem_complement_shift_vector=complement_shift,
            baked_potential_v=baked_potential,
            electrons_transferred_vector=electrons_vec,
            site_density_mol_m2=site_density,
            protons_transferred_vector=protons_vec,
            symmetry_factor_vector=beta_vec,
            kinetics_mode_vector=mode_vec,
            baked_ph=baked_ph,
            baked_temperature_k=baked_temp,
            double_layer_dipole_vector=dl_mu if has_dl else None,
            double_layer_polarizability_vector=dl_alpha if has_dl else None,
            double_layer_pzc_vector=dl_pzc if has_dl else None,
            double_layer_thickness_vector=dl_d if has_dl else None,
            ts_stark_dipole_vector=ts_mu if has_ts_dl else None,
            ts_stark_polarizability_vector=ts_alpha if has_ts_dl else None,
            ts_stark_pzc_vector=ts_pzc if has_ts_dl else None,
            ts_stark_thickness_vector=ts_d if has_ts_dl else None,
            uncompensated_resistance_ohm_m2=ru_val,
            double_layer_capacitance_f_m2=cdl_val,
        )

    def state_spec(self) -> StateSpec:
        if self.tracks_interfacial_potential:
            return StateSpec(
                name="meanfield_state",
                shape=(int(self.initial_coverages.size) + 1,),
                unit="mixed",
                owner="meanfield",
                constraints={},
            )
        return StateSpec(
            name="meanfield_surface_coverages",
            shape=self.initial_coverages.shape,
            unit="fraction",
            owner="meanfield",
            constraints={"minimum": 0.0, "maximum": 1.0},
        )

    def initialize(self, problem: object | None, context: RuntimeContext) -> jax.Array:
        del problem, context
        if self.tracks_interfacial_potential:
            return jnp.concatenate(
                [
                    self.initial_coverages,
                    jnp.asarray([self.baked_potential_v], dtype=float),
                ]
            )
        return self.initial_coverages

    def _local_state(self, global_state: jax.Array) -> jax.Array:
        start = self.meanfield_slice_start
        return jnp.asarray(global_state[start : start + self.initial_coverages.size])

    def _interfacial_potential_state(self, global_state: jax.Array) -> jax.Array:
        start = self.meanfield_slice_start
        return jnp.asarray(global_state[start + self.initial_coverages.size], dtype=float)

    def _potential_control_name(self, controls: RuntimeControls | None) -> str | None:
        if controls is None:
            return None
        for control_name, wrapper in controls.protocols.items():
            if getattr(wrapper, "kind", "") == "potential" or control_name == "potential":
                return control_name
        return None

    def _applied_potential_value(
        self,
        time: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls | None,
    ) -> jax.Array | None:
        ctrl = self._potential_control_name(controls)
        if ctrl is not None and controls is not None:
            return jnp.asarray(controls.value(ctrl, time), dtype=float)
        if "potential_v" in parameters.values:
            return jnp.asarray(parameters.get("potential_v"), dtype=float)
        return None

    def _boundary_layer_surface_conc(self, global_state: jax.Array | None) -> jax.Array | None:
        if self.boundary_layer_slice is None or global_state is None:
            return None
        bl_start, bl_pts, bl_sp = self.boundary_layer_slice
        conc = jnp.reshape(global_state[bl_start : bl_start + bl_pts * bl_sp], (bl_pts, bl_sp))
        return conc

    def _effective_net_rates(
        self,
        global_state: jax.Array,
        *,
        runtime: ThermoKineticParameters,
        temperature: Any,
        gas_partial_pressures: Any,
    ) -> jax.Array:
        local = self._local_state(global_state)
        rates = self.model.net_rates_array(
            local,
            parameters=runtime,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        if self.active_phase_global_index is not None:
            phi_active = global_state[self.active_phase_global_index]
            mask = (
                jnp.ones_like(rates, dtype=bool)
                if self.active_reaction_mask is None
                else jnp.asarray(self.active_reaction_mask, dtype=bool)
            )
            rates = jnp.where(mask, rates * phi_active, rates)
        return rates

    def _apply_potential_to_runtime(
        self,
        runtime: ThermoKineticParameters,
        *,
        potential: Any,
        ph: Any,
        temperature: Any,
    ) -> ThermoKineticParameters:
        eff_temp = (
            jnp.asarray(self.baked_temperature_k, dtype=float)
            if temperature is None
            else jnp.asarray(temperature, dtype=float)
        )
        eff_ph = (
            jnp.asarray(self.baked_ph, dtype=float) if ph is None else jnp.asarray(ph, dtype=float)
        )
        eff_pot = (
            jnp.asarray(self.baked_potential_v, dtype=float)
            if potential is None
            else jnp.asarray(potential, dtype=float)
        )

        updated_species_energies = runtime.species_energies
        dl_delta: jax.Array | None = None
        if self.double_layer_dipole_vector is not None and potential is not None:
            dl_alpha = (
                jnp.zeros_like(self.double_layer_dipole_vector)
                if self.double_layer_polarizability_vector is None
                else self.double_layer_polarizability_vector
            )
            dl_pzc = (
                jnp.zeros_like(self.double_layer_dipole_vector)
                if self.double_layer_pzc_vector is None
                else self.double_layer_pzc_vector
            )
            dl_d = (
                jnp.ones_like(self.double_layer_dipole_vector)
                if self.double_layer_thickness_vector is None
                else self.double_layer_thickness_vector
            )
            dl_new = double_layer_stark_shift(
                eff_pot,
                dipole_debye=self.double_layer_dipole_vector,
                polarizability_debye_per_v=dl_alpha,
                pzc_v=dl_pzc,
                double_layer_thickness_angstrom=dl_d,
            )
            dl_baked = double_layer_stark_shift(
                self.baked_potential_v,
                dipole_debye=self.double_layer_dipole_vector,
                polarizability_debye_per_v=dl_alpha,
                pzc_v=dl_pzc,
                double_layer_thickness_angstrom=dl_d,
            )
            dl_delta = dl_new - dl_baked
            updated_species_energies = updated_species_energies + dl_delta

        updated_ts_stark = runtime.transition_state_stark_shift
        if self.ts_stark_dipole_vector is not None and potential is not None:
            ts_alpha = (
                jnp.zeros_like(self.ts_stark_dipole_vector)
                if self.ts_stark_polarizability_vector is None
                else self.ts_stark_polarizability_vector
            )
            ts_pzc = (
                jnp.zeros_like(self.ts_stark_dipole_vector)
                if self.ts_stark_pzc_vector is None
                else self.ts_stark_pzc_vector
            )
            ts_d = (
                jnp.ones_like(self.ts_stark_dipole_vector)
                if self.ts_stark_thickness_vector is None
                else self.ts_stark_thickness_vector
            )
            updated_ts_stark = double_layer_stark_shift(
                eff_pot,
                dipole_debye=self.ts_stark_dipole_vector,
                polarizability_debye_per_v=ts_alpha,
                pzc_v=ts_pzc,
                double_layer_thickness_angstrom=ts_d,
            )

        if (self.electrochem_shift_vector is None and dl_delta is None) or (
            potential is None and ph is None
        ):
            return replace(
                runtime,
                species_energies=updated_species_energies,
                transition_state_stark_shift=updated_ts_stark,
            )

        if self.electrochem_shift_vector is not None:
            complement = (
                self.electrochem_shift_vector
                if self.electrochem_complement_shift_vector is None
                else self.electrochem_complement_shift_vector
            )
            n_e = self.electrochem_shift_vector + complement
            n_h = (
                n_e if self.protons_transferred_vector is None else self.protons_transferred_vector
            )
            beta = (
                jnp.where(
                    jnp.abs(n_e) > 0.0,
                    self.electrochem_shift_vector / jnp.where(n_e != 0.0, n_e, 1.0),
                    0.5,
                )
                if self.symmetry_factor_vector is None
                else self.symmetry_factor_vector
            )
            du_pot = eff_pot - self.baked_potential_v
            dph_therm = (
                LN_10 * K_B_EV * (eff_temp * eff_ph - self.baked_temperature_k * self.baked_ph)
            )
            dg_ec_delta = du_pot * n_e + dph_therm * n_h

            if self.protons_transferred_vector is None and ph is None:
                shift_f_delta = du_pot * self.electrochem_shift_vector
                shift_r_delta = du_pot * complement
            else:
                shift_f_delta = beta * dg_ec_delta
                shift_r_delta = (1.0 - beta) * dg_ec_delta
        else:
            dg_ec_delta = jnp.zeros_like(runtime.base_activation_energy)
            shift_f_delta = jnp.zeros_like(runtime.base_activation_energy)
            shift_r_delta = jnp.zeros_like(runtime.base_activation_energy)

        if dl_delta is not None:
            dl_is_delta = self.model.network.reactant_matrix.T @ dl_delta
            dl_fs_delta = self.model.network.product_matrix.T @ dl_delta
        else:
            dl_is_delta = jnp.zeros_like(runtime.base_activation_energy)
            dl_fs_delta = jnp.zeros_like(runtime.base_activation_energy)

        forward_raw = runtime.base_activation_energy + shift_f_delta - dl_is_delta
        raw_reverse = runtime.reverse_activation_energy
        reverse_array = (
            jnp.full_like(runtime.base_activation_energy, jnp.nan)
            if raw_reverse is None
            else raw_reverse
        )
        reverse_raw = reverse_array - shift_r_delta - dl_fs_delta
        finite_reverse = jnp.isfinite(reverse_array)
        delta_barrier = forward_raw - reverse_raw
        forward_clamped = jnp.maximum(
            forward_raw,
            jnp.where(finite_reverse, jnp.maximum(delta_barrier, 0.0), 0.0),
        )
        reverse_clamped = jnp.where(
            finite_reverse,
            jnp.maximum(reverse_raw, jnp.maximum(-delta_barrier, 0.0)),
            reverse_array,
        )
        if self.kinetics_mode_vector is not None:
            is_bv = self.kinetics_mode_vector == KINETICS_MODEL_BUTLER_VOLMER
            forward_clamped = jnp.where(is_bv, forward_clamped, runtime.base_activation_energy)
            reverse_clamped = jnp.where(is_bv, reverse_clamped, reverse_array)

        base_elec_shift = (
            jnp.zeros_like(runtime.base_activation_energy)
            if runtime.electrochem_energy_shift is None
            else runtime.electrochem_energy_shift
        )
        updated_elec_shift = base_elec_shift + dg_ec_delta
        return replace(
            runtime,
            species_energies=updated_species_energies,
            base_activation_energy=forward_clamped,
            reverse_activation_energy=reverse_clamped,
            electrochem_energy_shift=updated_elec_shift,
            transition_state_stark_shift=updated_ts_stark,
        )

    def _resolved_runtime_inputs(
        self,
        time: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls | None,
        *,
        global_state: jax.Array | None = None,
        potential_override: Any = None,
    ) -> tuple[ThermoKineticParameters, Any, Any]:
        kinetic = cast(ThermoKineticParameters | None, parameters.get("kinetic_parameters"))
        base_runtime = self.runtime_parameters if kinetic is None else kinetic
        temperature: Any = None
        fractions: Any = None
        potential: Any = None
        ph: Any = None
        if controls is not None:
            for control_name, wrapper in controls.protocols.items():
                kind = getattr(wrapper, "kind", "")
                if temperature is None and (kind == "temperature" or control_name == "temperature"):
                    temperature = controls.value(control_name, time)
                elif fractions is None and (kind == "feed" or control_name == "gas_mole_fractions"):
                    fractions = controls.value(control_name, time)
                elif potential is None and (kind == "potential" or control_name == "potential"):
                    potential = controls.value(control_name, time)
                elif ph is None and (kind == "ph" or control_name == "ph"):
                    ph = controls.value(control_name, time)
        if potential_override is not None:
            potential = potential_override
        elif self.tracks_interfacial_potential and global_state is not None:
            potential = self._interfacial_potential_state(global_state)
        elif potential is None and "potential_v" in parameters.values:
            potential = jnp.asarray(parameters.get("potential_v"), dtype=float)

        gas_partial_pressures: Any = None
        if fractions is not None:
            fractions = cast(Mapping[str, Any], fractions)
            pressures = jnp.zeros(len(self.model.gas_species), dtype=float)
            for index, name in enumerate(self.model.gas_species):
                if name in fractions:
                    pressures = pressures.at[index].set(fractions[name] * self.model.pressure_bar)
            gas_partial_pressures = pressures

        bl_conc = self._boundary_layer_surface_conc(global_state)
        if bl_conc is not None:
            if (
                ph is None
                and self.boundary_layer_couple_ph
                and self.boundary_layer_ph_fn is not None
            ):
                resolved_local_ph = self.boundary_layer_ph_fn(bl_conc)
                if resolved_local_ph is not None:
                    ph = resolved_local_ph
            if self.boundary_layer_species_map:
                pressures = (
                    jnp.asarray(self.model.gas_partial_pressures, dtype=float)
                    if gas_partial_pressures is None
                    else gas_partial_pressures
                )
                for bl_idx, gas_idx, c_ref in self.boundary_layer_species_map:
                    pressures = pressures.at[gas_idx].set(
                        jnp.maximum(bl_conc[0, bl_idx], 0.0) / float(c_ref)
                    )
                gas_partial_pressures = pressures

        r_u = float(parameters.get("uncompensated_resistance_ohm_m2", self.uncompensated_resistance_ohm_m2))  # type: ignore[arg-type]
        if (
            potential_override is None
            and not self.tracks_interfacial_potential
            and r_u > 0.0
            and potential is not None
            and global_state is not None
            and self.electrons_transferred_vector is not None
        ):
            # Implicit iR drop: bounded Newton to a potential tolerance with an
            # implicit-function-theorem jvp (transient AD never unrolls the loop).
            potential = _get_algebraic_ir_drop_solver(self)(
                jnp.asarray(potential, dtype=float),
                global_state,
                base_runtime,
                temperature,
                ph,
                gas_partial_pressures,
                r_u,
            )

        kinetic_potential = potential
        if (
            bl_conc is not None
            and self.boundary_layer_frumkin
            and self.boundary_layer_ohp_fn is not None
            and potential is not None
        ):
            kinetic_potential = jnp.asarray(potential, dtype=float) - self.boundary_layer_ohp_fn(
                bl_conc, jnp.asarray(potential, dtype=float)
            )
        runtime = self._apply_potential_to_runtime(
            base_runtime,
            potential=kinetic_potential,
            ph=ph,
            temperature=temperature,
        )
        return runtime, temperature, gas_partial_pressures

    def _resolved_circuit_state(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls | None,
    ) -> tuple[ThermoKineticParameters, Any, Any, jax.Array, jax.Array]:
        runtime, temperature, gas_partial_pressures = self._resolved_runtime_inputs(
            time, parameters, controls, global_state=global_state
        )
        u_app = self._applied_potential_value(time, parameters, controls)
        if u_app is None:
            u_app = jnp.asarray(self.baked_potential_v, dtype=float)
        if self.tracks_interfacial_potential:
            u_int = self._interfacial_potential_state(global_state)
        else:
            r_u = float(
                parameters.get(  # type: ignore[arg-type]
                    "uncompensated_resistance_ohm_m2", self.uncompensated_resistance_ohm_m2
                )
            )
            if r_u > 0.0 and self.electrons_transferred_vector is not None:
                n_vec = jnp.asarray(self.electrons_transferred_vector, dtype=float)
                rates = self._effective_net_rates(
                    global_state,
                    runtime=runtime,
                    temperature=temperature,
                    gas_partial_pressures=gas_partial_pressures,
                )
                j_f = -FARADAY * float(self.site_density_mol_m2) * jnp.sum(n_vec * rates)
                u_int = u_app - r_u * j_f
            else:
                u_int = u_app
        return runtime, temperature, gas_partial_pressures, u_app, u_int

    def rhs(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array:
        runtime, temperature, gas_partial_pressures, u_app, u_int = self._resolved_circuit_state(
            time, global_state, parameters, controls
        )
        if self.active_phase_global_index is None and not self.tracks_interfacial_potential:
            return self.model.surface_source_terms(
                self._local_state(global_state),
                parameters=runtime,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
            )
        rates = self._effective_net_rates(
            global_state,
            runtime=runtime,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        if self.model.n_adsorbates == 0:
            d_theta = jnp.zeros(0, dtype=float)
        else:
            ads_idx = jnp.asarray(self.model.adsorbate_indices, dtype=jnp.int32)
            d_theta = self.model.network.stoichiometric_matrix[ads_idx, :] @ rates
        if not self.tracks_interfacial_potential:
            return d_theta
        n_vec = (
            jnp.zeros_like(rates)
            if self.electrons_transferred_vector is None
            else jnp.asarray(self.electrons_transferred_vector, dtype=float)
        )
        j_f = -FARADAY * float(self.site_density_mol_m2) * jnp.sum(n_vec * rates)
        r_u = jnp.maximum(
            jnp.asarray(
                parameters.get(
                    "uncompensated_resistance_ohm_m2", self.uncompensated_resistance_ohm_m2
                ),
                dtype=float,
            ),
            1.0e-12,
        )
        c_dl = jnp.maximum(
            jnp.asarray(
                parameters.get("double_layer_capacitance_f_m2", self.double_layer_capacitance_f_m2),
                dtype=float,
            ),
            1.0e-12,
        )
        du_dt = (u_app - u_int - r_u * j_f) / (r_u * c_dl)
        return jnp.concatenate([d_theta, jnp.asarray([du_dt], dtype=float)])

    def observables(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls | None = None,
    ) -> Mapping[str, jax.Array]:
        runtime, temperature, gas_partial_pressures, u_app, u_int = self._resolved_circuit_state(
            time, global_state, parameters, controls
        )
        local = self._local_state(global_state)
        full = self.model.full_coverages(local)
        rates = self._effective_net_rates(
            global_state,
            runtime=runtime,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        values = {
            f"surface_coverages.{self.model.network.species_names[index]}": full[index]
            for index in self.model.network.surface_indices
        }
        values.update(
            {
                f"net_rates.{label}": value
                for label, value in zip(
                    self.model.network.reaction_labels,
                    rates,
                    strict=False,
                )
            }
        )
        c_dl = jnp.asarray(
            parameters.get("double_layer_capacitance_f_m2", self.double_layer_capacitance_f_m2),
            dtype=float,
        )
        r_u = jnp.asarray(
            parameters.get("uncompensated_resistance_ohm_m2", self.uncompensated_resistance_ohm_m2),
            dtype=float,
        )
        if self.electrons_transferred_vector is not None:
            n_vec = jnp.asarray(self.electrons_transferred_vector, dtype=float)
            partial_currents = -FARADAY * float(self.site_density_mol_m2) * n_vec * rates
            j_f = jnp.sum(partial_currents)
            values["faradaic_current_density_a_m2"] = j_f
            values.update(
                {
                    f"partial_current_density_a_m2.{label}": val
                    for label, val in zip(
                        self.model.network.reaction_labels,
                        partial_currents,
                        strict=False,
                    )
                }
            )
        else:
            j_f = jnp.asarray(0.0, dtype=float)

        if self.tracks_interfacial_potential:
            j_c = (u_app - u_int) / jnp.maximum(r_u, 1.0e-12) - j_f
        else:
            pot_ctrl = self._potential_control_name(controls)
            if pot_ctrl is not None and controls is not None:
                du_app_dt = jax.grad(
                    lambda t_in: jnp.asarray(controls.value(pot_ctrl, t_in), dtype=float)
                )(jnp.asarray(time, dtype=float))
                j_c = c_dl * du_app_dt
            else:
                j_c = jnp.asarray(0.0, dtype=float)

        if (
            self.electrons_transferred_vector is not None
            or float(self.double_layer_capacitance_f_m2) > 0.0
            or float(self.uncompensated_resistance_ohm_m2) > 0.0
        ):
            values["capacitive_current_density_a_m2"] = j_c
            values["total_current_density_a_m2"] = j_f + j_c
            values["interfacial_potential_v"] = u_int
        return values

    def invariants(self, global_state: jax.Array) -> Mapping[str, float | jax.Array]:
        local = self._local_state(global_state)
        full = self.model.full_coverages(local)
        site_errors = []
        for group_id, site_index in enumerate(self.model._site_group_site_indices):
            occupied = jnp.sum(jnp.where(self.model._adsorbate_group_ids == group_id, local, 0.0))
            site_errors.append(jnp.abs(full[site_index] + occupied - 1.0))
        site_balance_error = jnp.max(jnp.asarray(site_errors)) if site_errors else jnp.asarray(0.0)
        return {
            "finite": jnp.asarray(jnp.all(jnp.isfinite(local)), dtype=float),
            "site_balance_error": site_balance_error,
        }


@dataclass(frozen=True, slots=True)
class CompiledStudy:
    """Graph-oriented study compilation result preserving the legacy compiler output."""

    definition: StudyDefinition
    graph: CompiledRuntimeGraph
    controls: RuntimeControls
    parameters: RuntimeParameters
    context: RuntimeContext
    physical_problem: CompiledPhysicalProblem | None = None
    observation_channels: dict[str, CompiledObservationChannel] = field(default_factory=dict)
    inference_request: CompiledInferenceRequest | None = None
    design_request: CompiledDesignRequest | None = None

    @property
    def observation_models(self) -> dict[str, ObservationModel]:
        """Observation models keyed by the stable channel names from the experiment."""

        return {name: channel.model for name, channel in self.observation_channels.items()}

    @property
    def observations(self) -> dict[str, ObservationModel]:
        """Compatibility alias for callers using the shorter observation terminology."""

        return self.observation_models

    @property
    def compiled_problem(self) -> CompiledPhysicalProblem | None:
        """Backward-readable alias for the physical ``compile_problem`` result."""

        return self.physical_problem


def _resolve_problem(
    study: StudyDefinition,
    *,
    component_only: bool,
) -> ProblemDefinition | None:
    if isinstance(study.problem, ProblemDefinition):
        return study.problem
    path = Path(study.problem).expanduser()
    if path.is_file():
        return load_problem_definition_path(path)
    if component_only:
        return None
    raise FileNotFoundError(
        f"study problem reference {study.problem!r} does not exist; load a study file to resolve "
        "relative references, or pass components for a component-only study"
    )


def _compile_observation_channels(study: StudyDefinition) -> dict[str, CompiledObservationChannel]:
    if study.experiment is None:
        return {}
    compiled: dict[str, CompiledObservationChannel] = {}
    for channel in study.experiment.channels:
        config: dict[str, Any] = dict(channel.operator_parameters)
        if channel.operator.strip().lower().replace("-", "_") == "identity":
            config.setdefault("field", channel.observable)
        try:
            model = create_observation_model(channel.operator, **config)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"observation channel {channel.name!r} could not compile operator "
                f"{channel.operator!r}: {exc}"
            ) from exc
        compiled[channel.name] = CompiledObservationChannel(
            name=channel.name,
            model=model,
            observable=channel.observable,
            measurement_times_s=channel.times_s,
            spec=channel,
        )
    return compiled


def _compile_transform(name: str, raw: object) -> ParameterTransform:
    raw_value = raw
    if isinstance(raw_value, Mapping):
        config = {str(key): item for key, item in raw_value.items()}
        kind = str(config.pop("kind", config.pop("name", "identity")))
    else:
        kind = str(raw_value)
        config = {}
    try:
        return ParameterTransform(
            kind=TransformKind(kind.strip().lower()),
            lower=cast(float, config.get("lower", 0.0)),
            upper=cast(float, config.get("upper", 1.0)),
            size=cast(int | None, config.get("size")),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"inference parameter {name!r} has unsupported transform {raw_value!r}: {exc}"
        ) from exc


def _compile_inference_request(
    study: StudyDefinition,
    observation_channels: Mapping[str, CompiledObservationChannel],
) -> CompiledInferenceRequest | None:
    definition = study.inference
    if definition is None:
        return None
    missing = sorted(set(definition.observation_channels) - set(observation_channels))
    if missing:
        raise ValueError(
            "inference references unknown observation channel(s): " + ", ".join(missing)
        )
    parameters: dict[str, CompiledInferenceParameter] = {}
    for name, value in definition.parameters.items():
        annotation = definition.parameter_specs.get(name)
        category_name = "kinetic" if annotation is None else annotation.category
        transform_value = "identity" if annotation is None else annotation.transform
        try:
            category = ParameterCategory(category_name)
        except ValueError as exc:
            raise ValueError(
                f"inference parameter {name!r} has unsupported category {category_name!r}"
            ) from exc
        transform = _compile_transform(name, transform_value)
        spec = ParameterSpec(
            name=name,
            category=category,
            transform=transform,
            fixed=category is ParameterCategory.FIXED,
        )
        parameters[name] = CompiledInferenceParameter(
            value=value,
            spec=spec,
            inference_spec=annotation,
        )
    return CompiledInferenceRequest(
        method=definition.method.value,
        parameters=parameters,
        observation_channels=definition.observation_channels,
        seed=definition.seed,
        options=dict(definition.options),
    )


def _compile_design_request(study: StudyDefinition) -> CompiledDesignRequest | None:
    definition = study.design
    if definition is None:
        return None
    waveform_constraints = None
    if definition.waveform_constraints:
        waveform_config = dict(definition.waveform_constraints)
        for key in ("value_bounds", "charge_bounds", "energy_bounds"):
            raw_bounds = waveform_config.get(key)
            if isinstance(raw_bounds, (list, tuple)):
                waveform_config[key] = tuple(raw_bounds)
        try:
            waveform_constraints = WaveformConstraints(**cast(Any, waveform_config))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid design waveform constraints: {exc}") from exc
    return CompiledDesignRequest(
        objective=definition.objective,
        variables=cast(tuple[object, ...], definition.variables),
        protocol_refs=definition.protocol_refs,
        n_experiments=definition.n_experiments,
        batch_bo=definition.batch_bo,
        waveform_constraints=waveform_constraints,
        seed=definition.seed,
        options=dict(definition.options),
    )


def _surface_dynamics_from_metadata(
    raw: object,
    *,
    physical_problem: CompiledPhysicalProblem | None,
) -> Any | None:
    if not isinstance(raw, Mapping):
        return None
    from hetkin.surface_dynamics import (
        AdsorbateTransferRule,
        HysteresisDef,
        SurfaceDynamicsModel,
        SurfacePhaseDef,
        SurfaceTransitionDef,
    )

    phases_raw = raw.get("phases")
    if not isinstance(phases_raw, Sequence) or isinstance(phases_raw, (str, bytes)):
        raise ValueError("metadata.surface_dynamics.phases must be a non-empty sequence")
    phases = tuple(
        SurfacePhaseDef(
            name=str(item["name"]),
            site_families=tuple(str(s) for s in item.get("site_families", ("*",))),
            initial_fraction=float(item["initial_fraction"]),
            site_density=float(item.get("site_density", 1.0)),
            energy_shifts_ev={
                str(k): float(v) for k, v in dict(item.get("energy_shifts_ev", {})).items()
            },
            barrier_shifts_ev={
                str(k): float(v) for k, v in dict(item.get("barrier_shifts_ev", {})).items()
            },
        )
        for item in phases_raw
    )
    transitions_raw = raw.get("transitions", ())
    transitions = tuple(
        SurfaceTransitionDef(
            name=str(item["name"]),
            from_phase=str(item["from_phase"]),
            to_phase=str(item["to_phase"]),
            prefactor=float(item["prefactor"]),
            barrier_ev=float(item["barrier_ev"]),
            adsorbate_transfer=AdsorbateTransferRule(
                mode=cast(Any, str(item.get("adsorbate_transfer_mode", "retain"))),
                redistribution_weights={
                    str(k): float(v)
                    for k, v in dict(item.get("redistribution_weights", {})).items()
                },
            ),
            reversible=bool(item.get("reversible", True)),
            reaction_energy_ev=float(item.get("reaction_energy_ev", 0.0)),
            potential_coupling_ev_per_v=float(item.get("potential_coupling_ev_per_v", 0.0)),
            ph_coupling_ev=float(item.get("ph_coupling_ev", 0.0)),
            coverage_couplings_ev={
                str(k): float(v) for k, v in dict(item.get("coverage_couplings_ev", {})).items()
            },
            transfer_coefficient=float(item.get("transfer_coefficient", 0.5)),
            reference_potential_v=float(item.get("reference_potential_v", 0.0)),
            reference_ph=float(item.get("reference_ph", 0.0)),
        )
        for item in transitions_raw
    )
    adsorbates_raw = raw.get("adsorbates")
    if adsorbates_raw is not None:
        adsorbates = tuple(str(name) for name in adsorbates_raw)
    elif isinstance(physical_problem, CompiledMeanfieldProblem):
        mf = physical_problem.build_model()
        adsorbates = tuple(mf.network.species_names[idx] for idx in mf.adsorbate_indices)
    else:
        adsorbates = ()
    default_temp = (
        float(physical_problem.definition.conditions.temperature_k)
        if physical_problem is not None
        and isinstance(physical_problem.definition.conditions, ConditionSet)
        else 298.15
    )
    temperature_k = float(raw.get("temperature_k", default_temp))
    hyst_raw = raw.get("hysteresis")
    hysteresis = None
    if isinstance(hyst_raw, Mapping):
        hysteresis = HysteresisDef(
            relaxation_time_s=float(hyst_raw.get("relaxation_time_s", 1.0)),
            initial_value=float(hyst_raw.get("initial_value", 0.0)),
            potential_midpoint_v=float(hyst_raw.get("potential_midpoint_v", 0.0)),
            potential_scale_v=float(hyst_raw.get("potential_scale_v", 0.1)),
            coverage_couplings={
                str(k): float(v) for k, v in dict(hyst_raw.get("coverage_couplings", {})).items()
            },
        )
    return SurfaceDynamicsModel(
        phases=phases,
        transitions=transitions,
        adsorbates=adsorbates,
        temperature_k=temperature_k,
        hysteresis=hysteresis,
        potential_control_name=str(raw.get("potential_control_name", "potential")),
        ph_control_name=str(raw.get("ph_control_name", "ph")),
    )


def _extract_circuit_parameters(
    definition: ProblemDefinition,
    *,
    study_metadata: Mapping[str, object] | None = None,
) -> tuple[float, float]:
    """Read optional ``uncompensated_resistance_ohm_m2`` and ``double_layer_capacitance_f_m2``."""
    sources: list[Mapping[str, object]] = []
    if isinstance(study_metadata, Mapping):
        if isinstance(study_metadata.get("electrochem"), Mapping):
            sources.append(cast(Mapping[str, object], study_metadata["electrochem"]))
        sources.append(study_metadata)
    if isinstance(definition.conditions, ConditionSet) and definition.conditions.metadata:
        sources.append(definition.conditions.metadata)
    if definition.thermo.metadata:
        sources.append(definition.thermo.metadata)
    if definition.metadata:
        sources.append(definition.metadata)

    r_u = 0.0
    for src in sources:
        if (
            "uncompensated_resistance_ohm_m2" in src
            and src["uncompensated_resistance_ohm_m2"] is not None
        ):
            r_u = float(cast(Any, src["uncompensated_resistance_ohm_m2"]))
            break
    if r_u == 0.0 and definition.polarization is not None:
        r_u = float(definition.polarization.uncompensated_resistance_ohm_m2)

    c_dl = 0.0
    for src in sources:
        if (
            "double_layer_capacitance_f_m2" in src
            and src["double_layer_capacitance_f_m2"] is not None
        ):
            c_dl = float(cast(Any, src["double_layer_capacitance_f_m2"]))
            break
    return max(r_u, 0.0), max(c_dl, 0.0)


def _boundary_layer_from_metadata(
    raw: object,
    *,
    physical_problem: CompiledPhysicalProblem | None,
) -> PhysicsComponent | None:
    if not isinstance(raw, Mapping):
        return None
    from hetkin.electrochem import (
        BoundaryLayer,
        BoundaryLayerComponent,
        EDLBoundaryLayerComponent,
        PoissonNernstPlanckModel,
        build_edl_grid,
        make_aqueous_carbonate_source,
    )

    default_temp = (
        float(physical_problem.definition.conditions.temperature_k)
        if physical_problem is not None
        and isinstance(physical_problem.definition.conditions, ConditionSet)
        else 298.15
    )
    default_pot = (
        float(physical_problem.definition.conditions.potential_v or 0.0)
        if physical_problem is not None
        and isinstance(physical_problem.definition.conditions, ConditionSet)
        else 0.0
    )
    species = tuple(str(s) for s in raw["species"])
    diffs = tuple(float(v) for v in raw["diffusivities"])
    charges = tuple(float(v) for v in raw.get("charges", (0.0,) * len(species)))
    bulk_conc = tuple(float(v) for v in raw["bulk_concentrations"])
    n_pts = int(raw.get("n_points", 16))
    thickness = float(raw.get("thickness_m", raw.get("thickness", 50.0e-6)))
    temp_k = float(raw.get("temperature_k", default_temp))
    fluxes = raw.get("surface_fluxes")
    flux_tuple = None if fluxes is None else tuple(float(v) for v in fluxes)
    ph_species = None if raw.get("ph_species") is None else str(raw["ph_species"])

    rxn_source = None
    if bool(raw.get("carbonate_buffer", False)):
        rxn_source = make_aqueous_carbonate_source(
            species,
            temperature_k=temp_k,
            pka1=None if raw.get("pka1") is None else float(raw["pka1"]),
            pka2=None if raw.get("pka2") is None else float(raw["pka2"]),
            pkw=None if raw.get("pkw") is None else float(raw["pkw"]),
        )

    is_edl = any(
        k in raw
        for k in (
            "stern_capacitance_f_m2",
            "pzc_potential_v",
            "ion_diameters_m",
            "first_cell_width_m",
            "reaction_plane",
            "activity_coupled_equilibria",
            "relative_permittivity",
        )
    )
    if is_edl:
        first_cell = raw.get("first_cell_width_m")
        grid = (
            build_edl_grid(
                thickness_m=thickness,
                n_points=n_pts,
                first_cell_width_m=float(first_cell),
            )
            if first_cell is not None
            else None
        )
        stern_raw = raw.get("stern_capacitance_f_m2", 0.20)
        diam_raw = raw.get("ion_diameters_m")
        pnp = PoissonNernstPlanckModel(
            species=species,
            diffusivities=diffs,
            charges=charges,
            bulk_concentrations=bulk_conc,
            thickness=thickness,
            n_points=n_pts,
            grid=grid,
            first_cell_width_m=None if first_cell is None else float(first_cell),
            electrode_potential_v=float(raw.get("electrode_potential_v", default_pot)),
            pzc_potential_v=float(raw.get("pzc_potential_v", 0.0)),
            stern_capacitance_f_m2=None if stern_raw is None else float(stern_raw),
            relative_permittivity=float(raw.get("relative_permittivity", 78.36)),
            ion_diameters_m=(None if diam_raw is None else tuple(float(d) for d in diam_raw)),
            temperature_k=temp_k,
            reaction_source=rxn_source,
            ph_species=ph_species,
            reaction_plane=cast(Any, str(raw.get("reaction_plane", "ihp"))),
            reaction_plane_offset_m=float(raw.get("reaction_plane_offset_m", 0.0)),
            activity_coupled_equilibria=bool(raw.get("activity_coupled_equilibria", False)),
        )
        return EDLBoundaryLayerComponent(
            edl_model=pnp,
            surface_fluxes=flux_tuple,
            owner=str(raw.get("owner", "boundary_layer")),
        )

    bl = BoundaryLayer(
        n_points=n_pts,
        thickness=thickness,
        species=species,
        diffusivities=diffs,
        charges=charges,
        bulk_concentrations=bulk_conc,
        temperature_k=temp_k,
        reaction_source=rxn_source,
    )
    return BoundaryLayerComponent(
        boundary_layer=bl,
        surface_fluxes=flux_tuple,
        owner=str(raw.get("owner", "boundary_layer")),
        ph_species=ph_species,
        ph_reference_mol_m3=float(raw.get("ph_reference_mol_m3", 1000.0)),
        pkw=float(raw.get("pkw", 14.0)),
    )


def _wire_meanfield_and_components(
    physical_problem: CompiledPhysicalProblem | None,
    extra_components: tuple[PhysicsComponent, ...],
    study: StudyDefinition,
) -> tuple[PhysicsComponent, ...]:
    if not isinstance(physical_problem, CompiledMeanfieldProblem):
        return extra_components
    study_meta = study.metadata if isinstance(study.metadata, Mapping) else None
    mf_comp = CompiledMeanfieldPhysicsComponent.from_compiled(
        physical_problem,
        study_metadata=study_meta,
    )
    mf_size = int(mf_comp.state_spec().size or mf_comp.initial_coverages.size)
    wired_extra: list[PhysicsComponent] = []
    offset = mf_size
    sd_meta = study_meta.get("surface_dynamics") if study_meta is not None else None
    active_phase_cfg = sd_meta.get("active_phase") if isinstance(sd_meta, Mapping) else None
    active_rxns_cfg = sd_meta.get("active_reactions") if isinstance(sd_meta, Mapping) else None

    bl_info: tuple[int, Any, Mapping[str, object]] | None = None
    sd_indices: list[int] = []
    pot_state_index = (
        int(mf_comp.initial_coverages.size) if mf_comp.tracks_interfacial_potential else None
    )

    for comp in extra_components:
        if hasattr(comp, "phase_names") and hasattr(comp, "transitions"):
            sd_copy = copy.copy(comp)
            if mf_comp.active_phase_global_index is None:
                phase_names = tuple(cast(Any, sd_copy).phase_names)
                if active_phase_cfg is None:
                    phase_idx = 0
                elif isinstance(active_phase_cfg, int):
                    phase_idx = int(active_phase_cfg)
                elif str(active_phase_cfg) in phase_names:
                    phase_idx = phase_names.index(str(active_phase_cfg))
                else:
                    raise ValueError(
                        f"metadata.surface_dynamics.active_phase {active_phase_cfg!r} "
                        f"not in {phase_names}"
                    )
                if not 0 <= phase_idx < len(phase_names):
                    raise IndexError(f"active_phase index {phase_idx} out of range")
                active_mask: jax.Array | None = None
                if isinstance(active_rxns_cfg, Sequence) and not isinstance(
                    active_rxns_cfg, (str, bytes)
                ):
                    wanted = {str(label) for label in active_rxns_cfg}
                    active_mask = jnp.asarray(
                        [label in wanted for label in mf_comp.model.network.reaction_labels],
                        dtype=bool,
                    )
                mf_comp = replace(
                    mf_comp,
                    active_phase_global_index=offset + phase_idx,
                    active_reaction_mask=active_mask,
                    meanfield_slice_start=0,
                    state_input_scope="global",
                )
            ext_indices = {
                mf_comp.model.network.species_names[ads_idx]: state_pos
                for state_pos, ads_idx in enumerate(mf_comp.model.adsorbate_indices)
                if mf_comp.model.network.species_names[ads_idx] in cast(Any, sd_copy).adsorbates
            }
            cast(Any, sd_copy).state_input_scope = "global"
            cast(Any, sd_copy).local_slice_start = offset
            cast(Any, sd_copy).external_coverage_indices = ext_indices
            if pot_state_index is not None:
                cast(Any, sd_copy).external_potential_index = pot_state_index
            sd_indices.append(len(wired_extra))
            wired_extra.append(sd_copy)
        elif hasattr(comp, "edl_model") or hasattr(comp, "boundary_layer"):
            bl_cfg: Mapping[str, object] = {}
            if study_meta is not None:
                if isinstance(study_meta.get("edl"), Mapping):
                    bl_cfg = cast(Mapping[str, object], study_meta["edl"])
                elif isinstance(study_meta.get("boundary_layer"), Mapping):
                    bl_cfg = cast(Mapping[str, object], study_meta["boundary_layer"])
            bl_copy = copy.copy(comp)
            if bl_info is None:
                bl_info = (offset, bl_copy, bl_cfg)
            wired_extra.append(bl_copy)
        else:
            wired_extra.append(comp)
        spec = comp.state_spec()
        offset += int(spec.size) if spec.size is not None else int(math.prod(spec.shape or ()))

    if bl_info is not None:
        bl_offset, bl_comp, bl_cfg = bl_info
        is_edl = hasattr(bl_comp, "edl_model")
        transport_obj = getattr(bl_comp, "edl_model" if is_edl else "boundary_layer")
        bl_species = tuple(transport_obj.species)
        n_pts = int(transport_obj.n_points)
        n_sp = int(transport_obj.n_species)

        sp_mapping_raw = bl_cfg.get("species_mapping")
        sp_mapping: dict[str, str] = (
            {str(k): str(v) for k, v in sp_mapping_raw.items()}
            if isinstance(sp_mapping_raw, Mapping)
            else {}
        )
        act_ref = bl_cfg.get("activity_reference_mol_m3", 1000.0)
        gas_to_idx = {name: i for i, name in enumerate(mf_comp.model.gas_species)}
        bl_map_entries: list[tuple[int, int, float]] = []
        for bl_name, gas_name in sp_mapping.items():
            if bl_name in bl_species and gas_name in gas_to_idx:
                ref_v = (
                    float(act_ref.get(bl_name, 1000.0))
                    if isinstance(act_ref, Mapping)
                    else float(cast(Any, act_ref))
                )
                bl_map_entries.append((bl_species.index(bl_name), gas_to_idx[gas_name], ref_v))

        ph_fn = getattr(bl_comp, "local_ph_from_conc", None) or getattr(
            bl_comp, "local_ph_from_state", None
        )
        ohp_fn = getattr(bl_comp, "phi_ohp_from_state", None) if is_edl else None
        couple_ph = bool(bl_cfg.get("couple_ph_to_kinetics", True))
        frumkin = bool(bl_cfg.get("frumkin_correction", is_edl))
        mf_comp = replace(
            mf_comp,
            state_input_scope="global",
            boundary_layer_slice=(bl_offset, n_pts, n_sp),
            boundary_layer_ph_fn=ph_fn,
            boundary_layer_ohp_fn=ohp_fn,
            boundary_layer_species_map=tuple(bl_map_entries),
            boundary_layer_couple_ph=couple_ph,
            boundary_layer_frumkin=frumkin,
        )

        # Wire surface -> BL/EDL reaction fluxes whenever explicit flux evaluator is unset.
        stoich_weights_raw = bl_cfg.get("stoich_flux_weights")
        rxn_labels = tuple(mf_comp.model.network.reaction_labels)
        rxn_to_idx = {label: i for i, label in enumerate(rxn_labels)}
        stoich_np = np.asarray(mf_comp.model.network.stoichiometric_matrix, dtype=float)
        sp_names = tuple(mf_comp.model.network.species_names)
        prod_flux_np = np.zeros((n_sp, len(rxn_labels)), dtype=float)
        has_flux_coupling = False
        if isinstance(stoich_weights_raw, Mapping):
            for bl_name, w_map in stoich_weights_raw.items():
                if bl_name in bl_species and isinstance(w_map, Mapping):
                    b_i = bl_species.index(str(bl_name))
                    for rxn_label, coeff in w_map.items():
                        if str(rxn_label) in rxn_to_idx:
                            prod_flux_np[b_i, rxn_to_idx[str(rxn_label)]] += float(
                                mf_comp.site_density_mol_m2
                            ) * float(coeff)
                            has_flux_coupling = True
        for bl_name, gas_name in sp_mapping.items():
            if (
                bl_name in bl_species
                and gas_name in sp_names
                and not (isinstance(stoich_weights_raw, Mapping) and bl_name in stoich_weights_raw)
            ):
                b_i = bl_species.index(bl_name)
                g_i = sp_names.index(gas_name)
                prod_flux_np[b_i, :] += float(mf_comp.site_density_mol_m2) * stoich_np[g_i, :]
                has_flux_coupling = True

        if getattr(bl_comp, "flux_evaluator", None) is None and has_flux_coupling:
            prod_flux_jax = jnp.asarray(prod_flux_np, dtype=float)
            wired_mf = mf_comp

            def _coupled_flux_eval(
                time_in: jax.Array,
                state_in: jax.Array,
                params_in: RuntimeParameters,
                controls_in: RuntimeControls,
            ) -> jax.Array:
                rt, temp, gpp, _, _ = wired_mf._resolved_circuit_state(
                    time_in, state_in, params_in, controls_in
                )
                rates = wired_mf._effective_net_rates(
                    state_in,
                    runtime=rt,
                    temperature=temp,
                    gas_partial_pressures=gpp,
                )
                return -(prod_flux_jax @ rates)

            bl_repl = replace(
                bl_comp,
                state_input_scope="global",
                local_slice_start=bl_offset,
                flux_evaluator=_coupled_flux_eval,
                **(
                    {"external_potential_index": pot_state_index}
                    if is_edl and pot_state_index is not None
                    else {}
                ),
            )
            bl_comp_idx = next(i for i, item in enumerate(wired_extra) if item is bl_comp)
            wired_extra[bl_comp_idx] = bl_repl
            bl_comp = bl_repl

        if ph_fn is not None and sd_indices:
            resolved_ph_fn = ph_fn

            def _sd_ph_resolver(
                g_state: jax.Array,
                _t: jax.Array,
                params_in: RuntimeParameters,
                _controls: RuntimeControls,
            ) -> jax.Array:
                conc = jnp.reshape(g_state[bl_offset : bl_offset + n_pts * n_sp], (n_pts, n_sp))
                out = resolved_ph_fn(conc)
                if out is None:
                    return jnp.asarray(params_in.get("ph", 0.0), dtype=float)
                return jnp.asarray(out, dtype=float)

            for idx in sd_indices:
                cast(Any, wired_extra[idx]).external_ph_resolver = _sd_ph_resolver

    return (mf_comp, *wired_extra)


def compile_study(
    study: StudyDefinition,
    *,
    components: Sequence[PhysicsComponent] = (),
    parameters: RuntimeParameters | Mapping[str, object] | None = None,
) -> CompiledStudy:
    """Compile a study without duplicating or changing ``compile_problem``.

    The physical ProblemDefinition, when present, is compiled through the existing
    family compiler and retained beside the component graph. Passing explicit
    components permits small component-only studies whose problem reference is a
    descriptive placeholder rather than a chemistry payload.
    """

    if not isinstance(study, StudyDefinition):
        raise TypeError("compile_study requires a StudyDefinition")
    component_list = list(components)
    meta = study.metadata if isinstance(study.metadata, Mapping) else {}
    has_meta_components = "surface_dynamics" in meta or "boundary_layer" in meta or "edl" in meta
    problem = _resolve_problem(study, component_only=bool(component_list or has_meta_components))
    physical_problem = None if problem is None else compile_problem(problem)
    if "surface_dynamics" in meta and not any(
        hasattr(c, "phase_names") and hasattr(c, "transitions") for c in component_list
    ):
        sd_meta_comp = _surface_dynamics_from_metadata(
            meta["surface_dynamics"], physical_problem=physical_problem
        )
        if sd_meta_comp is not None:
            component_list.append(sd_meta_comp)
    bl_or_edl_meta = meta.get("edl") if "edl" in meta else meta.get("boundary_layer")
    if bl_or_edl_meta is not None and not any(
        getattr(c.state_spec(), "owner", "") in {"boundary_layer", "edl"} for c in component_list
    ):
        bl_meta_comp = _boundary_layer_from_metadata(
            bl_or_edl_meta, physical_problem=physical_problem
        )
        if bl_meta_comp is not None:
            component_list.append(bl_meta_comp)
    component_tuple = tuple(component_list)
    graph_components = component_tuple
    if isinstance(physical_problem, CompiledMeanfieldProblem):
        graph_components = _wire_meanfield_and_components(physical_problem, component_tuple, study)
    elif isinstance(physical_problem, CompiledLatticeProblem) and not component_tuple:
        raise NotImplementedError(
            "compile_study cannot expose a lattice problem as an ODE runtime graph; "
            "pass an explicit PhysicsComponent adapter or use prepare_run()/run()"
        )
    controls = RuntimeControls(study.protocols)
    runtime_parameters = (
        parameters
        if isinstance(parameters, RuntimeParameters)
        else RuntimeParameters({} if parameters is None else parameters)
    )
    context = RuntimeContext(
        problem=problem,
        compiled_problem=physical_problem,
        metadata={"study_name": study.name, **study.metadata},
    )
    observation_channels = _compile_observation_channels(study)
    inference_request = _compile_inference_request(study, observation_channels)
    design_request = _compile_design_request(study)
    return CompiledStudy(
        definition=study,
        graph=CompiledRuntimeGraph.compile(graph_components),
        controls=controls,
        parameters=runtime_parameters,
        context=context,
        physical_problem=physical_problem,
        observation_channels=observation_channels,
        inference_request=inference_request,
        design_request=design_request,
    )


def resolve_study_time_span(
    study: StudyDefinition,
    *,
    physical_problem: CompiledPhysicalProblem | None = None,
) -> tuple[float, float]:
    """Return the execution window: solver transient settings, else data extent.

    The end time prefers the problem's declared transient end time. When the
    problem declares none, the latest observation-channel measurement time
    bounds the run so the data window is always covered.

    This is a pure function over schema and compiled-problem data, so it lives in
    the compile layer rather than in execution; the execution runner and the
    compiled likelihood both call it.
    """

    problem = study.problem if physical_problem is None else physical_problem.definition
    end_time: float | None = None
    solver = getattr(problem, "solver", None)
    meanfield = getattr(solver, "meanfield", None)
    if meanfield is not None:
        declared = getattr(meanfield, "transient_end_time_s", None)
        if declared is not None and float(declared) > 0.0:
            end_time = float(declared)
    latest_channel_time = 0.0
    if study.experiment is not None:
        for channel in study.experiment.channels:
            if channel.times_s:
                latest_channel_time = max(latest_channel_time, float(channel.times_s[-1]))
    if end_time is None:
        end_time = latest_channel_time if latest_channel_time > 0.0 else 1.0
    return 0.0, end_time


__all__ = [
    "CompiledDesignRequest",
    "CompiledInferenceParameter",
    "CompiledInferenceRequest",
    "CompiledMeanfieldPhysicsComponent",
    "CompiledObservationChannel",
    "CompiledPhysicalProblem",
    "CompiledStudy",
    "compile_study",
    "resolve_study_time_span",
]
