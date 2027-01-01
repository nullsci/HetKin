"""Compile a StudyDefinition into an executable physical likelihood.

``compile_study_likelihood`` lowers a study's inference request (parameter
bindings, observation channels, noise models) onto the *protocol-aware*
coupled forward model: every likelihood evaluation executes the segmented
coupled runtime graph under its protocols, scoring predictions through the
configured :mod:`hetkin.observations` operators and noise likelihoods. Both
multi-jump pulsed studies and multimodal observation operators support JAX
automatic differentiation (via segmented ``jax.lax.scan`` over Diffrax solves),
with explicit diagnostic fallback reporting whenever finite differences are used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import logging
import re
from typing import Any, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

from hetkin.core import ThermoKineticParameters
from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.components import RuntimeControls, RuntimeParameters
from hetkin.inference import laplace_posterior
from hetkin.inference.problem import (
    _ESTIMABLE_FIELDS,
    MAPResult,
    PosteriorResult,
    _check_slot_thermodynamic_consistency,
    _parse_slot,
    _resolve_slot_name,
)
from hetkin.observations.likelihoods import log_likelihood as _obs_log_likelihood
from hetkin.schema import StudyDefinition
from hetkin.schema.observation import NoiseKind

from .compiler import CompiledMeanfieldProblem
from .study_compiler import (
    CompiledMeanfieldPhysicsComponent,
    CompiledObservationChannel,
    CompiledStudy,
    compile_study,
    resolve_study_time_span,
)

_SLOT_RE = re.compile(r"^[a-z_]+\[\d+\]$")
_LOGGER = logging.getLogger(__name__)
# Relative step for the Hessian-by-gradient-differences used by non-Gaussian
# Laplace channels (truncation error O(step^2), cancellation ~1e-11 relative).
_LAPLACE_HESSIAN_FD_RELATIVE_STEP = 1.0e-5


@dataclass(frozen=True, slots=True)
class StudySlotBinding:
    """One inference parameter bound to kinetic, surface-dynamics, or calibration slots."""

    name: str
    field_name: str
    index: int
    target: str = "kinetic"
    channel_name: str | None = None
    calibration_key: str | None = None

    @property
    def slot(self) -> str:
        if self.target == "calibration" and self.channel_name and self.calibration_key:
            return f"calibration.{self.channel_name}.{self.calibration_key}"
        if self.target == "surface_dynamics":
            return f"surface_dynamics.{self.field_name}[{self.index}]"
        return f"{self.field_name}[{self.index}]"


def enrich_study_trajectory_mapping(
    times: jax.Array,
    obs_dict: Mapping[str, jax.Array],
    controls: RuntimeControls | None,
    *,
    species_names: Sequence[str] = (),
    adsorbate_indices: Sequence[int] | None = None,
    reaction_labels: Sequence[str] = (),
    components: Sequence[Any] = (),
) -> dict[str, object]:
    """Attach canonical unprefixed trajectory aliases beside namespaced graph observables."""

    mapping: dict[str, object] = {"times": times, **dict(obs_dict)}
    if "coverages" not in mapping:
        idx_iter = (
            adsorbate_indices if adsorbate_indices is not None else tuple(range(len(species_names)))
        )
        cov_cols = [
            obs_dict[f"meanfield.surface_coverages.{species_names[idx]}"]
            for idx in idx_iter
            if 0 <= idx < len(species_names)
            and f"meanfield.surface_coverages.{species_names[idx]}" in obs_dict
        ]
        if cov_cols:
            mapping["coverages"] = jnp.stack(cov_cols, axis=1)
    if "net_rates" not in mapping:
        rate_cols = [
            obs_dict[f"meanfield.net_rates.{label}"]
            for label in reaction_labels
            if f"meanfield.net_rates.{label}" in obs_dict
        ]
        if rate_cols:
            mapping["net_rates"] = jnp.stack(rate_cols, axis=1)
    if "phase_fractions" not in mapping:
        phase_names: Sequence[str] = ()
        for comp in components:
            if hasattr(comp, "phase_names"):
                phase_names = tuple(cast(Any, comp).phase_names)
                break
        if not phase_names:
            prefix = "surface_dynamics.phase_fraction."
            phase_names = tuple(
                k.removeprefix(prefix) for k in obs_dict if str(k).startswith(prefix)
            )
        phase_cols = [
            obs_dict[f"surface_dynamics.phase_fraction.{name}"]
            for name in phase_names
            if f"surface_dynamics.phase_fraction.{name}" in obs_dict
        ]
        if phase_cols:
            mapping["phase_fractions"] = jnp.stack(phase_cols, axis=1)
    if "faradaic_current_density_a_m2" not in mapping:
        for candidate in (
            "meanfield.faradaic_current_density_a_m2",
            "faradaic_current_density_a_m2",
        ):
            if candidate in obs_dict:
                mapping["faradaic_current_density_a_m2"] = obs_dict[candidate]
                break
    if "capacitive_current_density_a_m2" not in mapping:
        for candidate in (
            "meanfield.capacitive_current_density_a_m2",
            "capacitive_current_density_a_m2",
        ):
            if candidate in obs_dict:
                mapping["capacitive_current_density_a_m2"] = obs_dict[candidate]
                break
        else:
            mapping["capacitive_current_density_a_m2"] = jnp.zeros_like(times)
    if "total_current_density_a_m2" not in mapping:
        for candidate in (
            "meanfield.total_current_density_a_m2",
            "total_current_density_a_m2",
        ):
            if candidate in obs_dict:
                mapping["total_current_density_a_m2"] = obs_dict[candidate]
                break
        else:
            j_f = mapping.get("faradaic_current_density_a_m2")
            j_c = mapping.get("capacitive_current_density_a_m2")
            if j_f is not None and j_c is not None:
                mapping["total_current_density_a_m2"] = jnp.asarray(j_f) + jnp.asarray(j_c)
    if "interfacial_potential_v" not in mapping:
        for candidate in (
            "meanfield.interfacial_potential_v",
            "interfacial_potential_v",
        ):
            if candidate in obs_dict:
                mapping["interfacial_potential_v"] = obs_dict[candidate]
                break
    if "potential_v" not in mapping and controls is not None:
        for ctrl_name, wrapper in controls.protocols.items():
            if getattr(wrapper, "kind", "") == "potential" or ctrl_name == "potential":
                mapping["potential_v"] = jax.vmap(lambda t, cn=ctrl_name: controls.value(cn, t))(
                    times
                )
                break
    return mapping


def _resolve_binding(
    name: str,
    options: Mapping[str, object],
    reaction_labels: Sequence[str],
    *,
    surface_transition_names: Sequence[str] = (),
) -> tuple[str, int, str, str | None, str | None]:
    target = str(options.get("target") or "").strip().lower()
    channel = options.get("channel") or options.get("calibration_channel")
    cal_key = options.get("calibration_key") or options.get("parameter")
    if target == "calibration" or (channel is not None and cal_key is not None):
        if channel is None or cal_key is None:
            raise ValueError(
                f"inference parameter {name!r}: calibration binding requires options.channel and options.parameter"
            )
        return str(cal_key), 0, "calibration", str(channel), str(cal_key)
    if target in {"surface_dynamics", "dynamic_surface"}:
        field_name = str(options.get("field") or "surface_transition_barrier_shifts_ev")
        trans_name = options.get("transition")
        if trans_name is not None:
            label = str(trans_name)
            if label not in surface_transition_names:
                raise ValueError(
                    f"inference parameter {name!r}: unknown surface transition {label!r}"
                )
            return field_name, surface_transition_names.index(label), "surface_dynamics", None, None
        raw_index = options.get("index")
        if raw_index is not None:
            idx = int(cast(Any, raw_index))
            return field_name, idx, "surface_dynamics", None, None
        raise ValueError(
            f"inference parameter {name!r}: surface_dynamics binding requires options.transition or options.index"
        )
    slot = options.get("slot")
    if slot is not None:
        fn, idx = _parse_slot(str(slot))
        return fn, idx, "kinetic", None, None
    field_name_opt = options.get("field")
    if field_name_opt is not None:
        if str(field_name_opt) not in _ESTIMABLE_FIELDS:
            raise ValueError(
                f"inference parameter {name!r}: field must be one of {_ESTIMABLE_FIELDS}, "
                f"got {field_name_opt!r}"
            )
        reaction = options.get("reaction")
        if reaction is None:
            raise ValueError(
                f"inference parameter {name!r}: options.field requires options.reaction"
            )
        label = str(reaction)
        if label not in reaction_labels:
            raise ValueError(
                f"inference parameter {name!r}: unknown reaction {label!r}; "
                f"reactions are {tuple(reaction_labels)}"
            )
        return str(field_name_opt), reaction_labels.index(label), "kinetic", None, None
    if _SLOT_RE.match(name):
        fn, idx = _parse_slot(name)
        return fn, idx, "kinetic", None, None
    raise ValueError(
        f"inference parameter {name!r} cannot resolve to a parameter slot; provide "
        "options.slot ('field[index]'), or options.field plus options.reaction, or name the "
        "parameter as a slot"
    )


@dataclass(frozen=True, slots=True)
class _ChannelLikelihood:
    name: str
    channel: CompiledObservationChannel
    values: tuple[float, ...]
    sigma: float
    sigmas: tuple[float, ...] = ()
    observed_array: np.ndarray | None = None
    noise_config: Any = None


class CoupledRunner(Protocol):
    """Integrates a compiled runtime graph over its protocols.

    The compile layer declares this interface so a compiled likelihood can execute
    physics without ever importing the execution layer. Any callable with a
    compatible signature can be injected; :func:`hetkin.execution.coupled_runner.
    run_coupled` is the implementation that :mod:`hetkin.execution` binds by default.
    """

    def __call__(
        self,
        graph_or_study: Any,
        *,
        start_time: float,
        end_time: float,
        parameters: RuntimeParameters | None = None,
        controls: RuntimeControls | None = None,
        save_times: Any = None,
        solver: Any = "explicit",
        rtol: float = 1.0e-6,
        atol: float = 1.0e-8,
        term: Any = None,
        solver_args: tuple[object, ...] | None = None,
    ) -> Any: ...


_COUPLED_RUNNER: CoupledRunner | None = None


def register_coupled_runner(runner: CoupledRunner) -> None:
    """Bind the execution-layer coupled runner used to evaluate likelihoods.

    :mod:`hetkin.execution.coupled_runner` calls this at import time, so importing
    the execution layer is all a caller needs. Binding is the *only* way the runner
    becomes available: this module never imports :mod:`hetkin.execution` itself, which
    is what keeps ``compile`` and ``execution`` free of any import edge in either
    direction.
    """

    global _COUPLED_RUNNER
    _COUPLED_RUNNER = runner


def _resolve_coupled_runner() -> CoupledRunner:
    """Return the bound runner or explain precisely how to supply one.

    Evaluating a compiled likelihood requires the execution layer, so the caller
    has to make it available: either import :mod:`hetkin.execution` (which binds
    :func:`run_coupled` automatically) or pass ``runner=...`` explicitly.
    """

    if _COUPLED_RUNNER is not None:
        return _COUPLED_RUNNER
    raise RuntimeError(
        "no coupled runner is bound, so this compiled likelihood cannot execute physics. "
        "Either `import hetkin.execution` (which binds run_coupled automatically) or pass "
        "the runner explicitly via StudyLikelihood(runner=...) or "
        "hetkin.compile.register_coupled_runner(...)."
    )


@dataclass(frozen=True)
class StudyLikelihood:
    """Executable gaussian study likelihood over the coupled forward model."""

    study: StudyDefinition
    model: Any
    base_parameters: ThermoKineticParameters
    controls: RuntimeControls
    bindings: tuple[StudySlotBinding, ...]
    channels: tuple[_ChannelLikelihood, ...]
    prior_mean: tuple[float | None, ...]
    prior_std: tuple[float | None, ...]
    bounds: tuple[tuple[float | None, float | None], ...]
    start_time: float
    end_time: float
    save_times: tuple[float, ...]
    solver: str = "explicit"
    rtol: float = 1.0e-6
    atol: float = 1.0e-8
    _base_component: Any = field(default=None, repr=False, compare=False)
    _graph: Any = field(default=None, repr=False, compare=False)
    # Mutable compile-reuse state (bounded, GC-evicting caches keyed by controls identity).
    _terms: BoundedIdentityCache[Any] = field(
        default_factory=lambda: BoundedIdentityCache(maxsize=32),
        repr=False,
        compare=False,
    )
    _jax_caches: BoundedIdentityCache[tuple[Any, Any, Any]] = field(
        default_factory=lambda: BoundedIdentityCache(maxsize=32),
        repr=False,
        compare=False,
    )
    _last_vag: list[tuple[bytes, float, np.ndarray] | None] = field(
        default_factory=lambda: [None], repr=False, compare=False
    )
    _surface_transition_count: int = 0
    _reference_overrides: tuple[float, ...] | None = None
    # Optional execution runner; unset means resolve the registered default.
    runner: CoupledRunner | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------
    # Parameter bookkeeping
    # ------------------------------------------------------------------

    def reference_vector(self) -> np.ndarray:
        if self._reference_overrides is not None and len(self._reference_overrides) == len(
            self.bindings
        ):
            return np.asarray(self._reference_overrides, dtype=float)
        values = []
        for binding in self.bindings:
            if binding.target == "kinetic":
                values.append(
                    float(getattr(self.base_parameters, binding.field_name)[binding.index])
                )
            elif binding.target == "surface_dynamics":
                values.append(1.0 if "scale" in binding.field_name else 0.0)
            else:
                values.append(1.0)
        return np.asarray(values, dtype=float)

    def binding_names(self) -> tuple[str, ...]:
        return tuple(binding.name for binding in self.bindings)

    def build_parameters(
        self, vector: Sequence[float] | np.ndarray | jax.Array
    ) -> ThermoKineticParameters:
        values = jnp.asarray(vector, dtype=float)
        params: ThermoKineticParameters = self.base_parameters
        for position, binding in enumerate(self.bindings):
            if binding.target != "kinetic":
                continue
            array = jnp.asarray(getattr(params, binding.field_name), dtype=float)
            array = array.at[binding.index].set(values[position])
            params = replace(params, **{binding.field_name: array})  # type: ignore[arg-type]
        return params

    def _runtime_parameters_for(
        self, vector: Sequence[float] | np.ndarray | jax.Array
    ) -> RuntimeParameters:
        values = jnp.asarray(vector, dtype=float)
        payload: dict[str, Any] = {"kinetic_parameters": self.build_parameters(values)}
        n_trans = int(self._surface_transition_count)
        if n_trans > 0:
            barrier_shifts = jnp.zeros((n_trans,), dtype=float)
            prefactor_scales = jnp.ones((n_trans,), dtype=float)
            has_b = False
            has_s = False
            for position, binding in enumerate(self.bindings):
                if binding.target != "surface_dynamics":
                    continue
                if "scale" in binding.field_name:
                    prefactor_scales = prefactor_scales.at[binding.index].set(values[position])
                    has_s = True
                else:
                    barrier_shifts = barrier_shifts.at[binding.index].set(values[position])
                    has_b = True
            if has_b:
                payload["surface_transition_barrier_shifts_ev"] = barrier_shifts
            if has_s:
                payload["surface_transition_prefactor_scales"] = prefactor_scales
        return RuntimeParameters(payload)

    def _calibration_for(
        self, vector: Sequence[float] | np.ndarray | jax.Array
    ) -> dict[str, dict[str, jax.Array]]:
        values = jnp.asarray(vector, dtype=float)
        by_channel: dict[str, dict[str, jax.Array]] = {}
        for position, binding in enumerate(self.bindings):
            if (
                binding.target == "calibration"
                and binding.channel_name is not None
                and binding.calibration_key is not None
            ):
                by_channel.setdefault(binding.channel_name, {})[binding.calibration_key] = values[
                    position
                ]
        return by_channel

    def _enrich_trajectory_mapping(
        self,
        times: jax.Array,
        obs_dict: Mapping[str, jax.Array],
        controls: RuntimeControls | None,
    ) -> dict[str, object]:
        return enrich_study_trajectory_mapping(
            times,
            obs_dict,
            controls,
            species_names=self.model.network.species_names,
            adsorbate_indices=self.model.adsorbate_indices,
            reaction_labels=self.model.network.reaction_labels,
            components=() if self._graph is None else self._graph.components,
        )

    # ------------------------------------------------------------------
    # Forward model
    # ------------------------------------------------------------------

    def _term_for(self, controls: RuntimeControls | None) -> Any:
        """A stable diffrax ODETerm per controls object (cached and pinned)."""

        import diffrax

        target = self.controls if controls is None else controls
        key = identity_token(target)
        cached = self._terms.get(key)
        if cached is not None:
            return cached
        graph = self._graph
        likelihood = self
        get_target = weak_object_accessor(target)

        def rhs(time: Any, vector: Any, args: Any) -> Any:
            # Runge--Kutta stages can extend beyond a segment. The closing
            # stage must still sample the left limit at a control jump.
            if len(args) == 3:
                time = jnp.clip(time + args[1], args[1], jnp.nextafter(args[2], args[1]))
            return graph.rhs(
                jnp.asarray(time),
                vector,
                likelihood._runtime_parameters_for(args[0]),
                get_target(),
            )

        built = diffrax.ODETerm(rhs)
        self._terms.set(key, built, tracked_objects=(target,))
        return built

    def _jax_kernels_for(self, controls: RuntimeControls | None) -> tuple[Any, Any, Any]:
        """Return ``(jit_predict, jit_value_and_grad, jit_jacobian)`` for ``controls``."""

        target = self.controls if controls is None else controls
        key = identity_token(target)
        cached = self._jax_caches.get(key)
        if cached is not None:
            return cached

        import diffrax

        from hetkin.core.components import RuntimeContext

        start = float(self.start_time)
        end = float(self.end_time)
        if end <= start:
            raise ValueError("fast JAX study predictor requires end_time > start_time")
        boundaries = tuple(
            float(b)
            for b in target.discontinuities(start, end)
            if start + 1.0e-15 < float(b) < end - 1.0e-15
        )
        requested = tuple(sorted({start, end, *boundaries, *(float(v) for v in self.save_times)}))
        split_points = (start, *boundaries, end)
        seg_starts: list[float] = []
        seg_ends: list[float] = []
        seg_dt0s: list[float] = []
        seg_reqs: list[list[float]] = []
        for seg_start, seg_end in zip(split_points, split_points[1:], strict=False):
            req = [v for v in requested if seg_start <= v <= seg_end]
            if not req:
                req = [float(seg_start), float(seg_end)]
            seg_starts.append(float(seg_start))
            seg_ends.append(float(seg_end))
            # Initial step: let the step-size controller start SMALL. A coarse
            # dt0 (= span/100, up to 1e-4 s) as the first guess makes the
            # PID controller reject-collapse at tight tolerances (measured:
            # >262k steps to exhaustion at rtol 1e-7 on a pulsed CO2RR study
            # vs ~100 accepted steps per segment starting from 1e-7 s).
            seg_dt0s.append(max(min((seg_end - seg_start) / 100.0, 1.0e-7), 1.0e-10))
            seg_reqs.append(req)
        max_pts = max(len(req) for req in seg_reqs)
        ts_padded = [
            req + [seg_ends[idx]] * (max_pts - len(req)) for idx, req in enumerate(seg_reqs)
        ]
        # Gather exact continuous samples in ``requested`` order: segment 0 keeps all its points,
        # subsequent segments skip their left boundary (already emitted at segment k-1's end).
        gather_indices_list: list[int] = []
        for seg_idx, req in enumerate(seg_reqs):
            start_col = 0 if seg_idx == 0 else 1
            for col in range(start_col, len(req)):
                gather_indices_list.append(seg_idx * max_pts + col)

        t0_arr = jnp.asarray(seg_starts, dtype=float)
        t1_arr = jnp.asarray(seg_ends, dtype=float)
        dt0_arr = jnp.asarray(seg_dt0s, dtype=float)
        ts_arr = jnp.asarray(ts_padded, dtype=float)
        gather_idx_arr = jnp.asarray(gather_indices_list, dtype=jnp.int32)
        times_req = jnp.asarray(requested, dtype=float)

        solver_name = str(self.solver).strip().lower()
        if solver_name in {"explicit", "tsit5"}:
            diffrax_solver: diffrax.AbstractSolver = diffrax.Tsit5()
        elif solver_name in {"implicit", "kvaerno5"}:
            diffrax_solver = diffrax.Kvaerno5()
        else:
            raise ValueError("coupled solver must be explicit/tsit5 or implicit/kvaerno5")
        controller = diffrax.PIDController(rtol=float(self.rtol), atol=float(self.atol))
        init_state = self._graph.initialize(RuntimeContext())
        term = self._term_for(target)
        graph = self._graph
        likelihood = self
        meas_times = tuple(
            jnp.asarray(entry.channel.measurement_times_s, dtype=float) for entry in self.channels
        )
        observed_blocks = tuple(
            jnp.asarray(
                entry.observed_array if entry.observed_array is not None else entry.values,
                dtype=float,
            )
            for entry in self.channels
        )
        noise_configs = tuple(entry.noise_config for entry in self.channels)

        def _solve_and_predict_blocks(vector: jax.Array) -> tuple[jax.Array, ...]:
            runtime_params = likelihood._runtime_parameters_for(vector)
            cal_map = likelihood._calibration_for(vector)
            if len(seg_starts) == 1:
                sol = diffrax.diffeqsolve(
                    term,
                    solver=diffrax_solver,
                    t0=float(seg_starts[0]),
                    t1=float(seg_ends[0]),
                    dt0=float(seg_dt0s[0]),
                    y0=init_state,
                    args=(vector,),
                    saveat=diffrax.SaveAt(ts=times_req),
                    stepsize_controller=controller,
                    max_steps=262_144,
                    throw=False,
                )
                ok = sol.result == diffrax.RESULTS.successful
                # diffrax returns ys=None (Python None, eager mode) for some
                # failed solves; substitute a NaN block so downstream JAX ops
                # see the failure as the penalty wall, not a TypeError.
                ys_raw = sol.ys
                if ys_raw is None:
                    ys_flat = cast(
                        jax.Array,
                        jnp.full((len(times_req), init_state.shape[0]), jnp.nan),
                    )
                else:
                    ys_flat = cast(
                        jax.Array, jnp.where(ok, ys_raw, jnp.full(ys_raw.shape, jnp.nan))
                    )
            else:

                def _scan_seg(
                    state: jax.Array,
                    seg_inp: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
                ) -> tuple[jax.Array, jax.Array]:
                    # Reset the time origin at each jump so that very small
                    # post-jump steps remain resolvable at long absolute times.
                    t0_s, t1_s, dt0_s, ts_s = seg_inp
                    sol = diffrax.diffeqsolve(
                        term,
                        solver=diffrax_solver,
                        t0=0.0,
                        t1=t1_s - t0_s,
                        dt0=dt0_s,
                        y0=state,
                        args=(vector, t0_s, t1_s),
                        saveat=diffrax.SaveAt(ts=ts_s - t0_s),
                        stepsize_controller=controller,
                        max_steps=262_144,
                        throw=False,
                    )
                    ok = sol.result == diffrax.RESULTS.successful
                    ys_raw = sol.ys
                    if ys_raw is None:
                        seg_ys = cast(
                            jax.Array,
                            jnp.full((ts_s.shape[0], state.shape[0]), jnp.nan),
                        )
                    else:
                        seg_ys = cast(
                            jax.Array,
                            jnp.where(ok, ys_raw, jnp.full(ys_raw.shape, jnp.nan)),
                        )
                    return seg_ys[-1], seg_ys

                _, ys_seg = jax.lax.scan(_scan_seg, init_state, (t0_arr, t1_arr, dt0_arr, ts_arr))
                ys_flat = ys_seg.reshape((-1, init_state.shape[0]))[gather_idx_arr]

            obs_dict = jax.vmap(
                lambda t_i, y_i: graph.observables(t_i, y_i, runtime_params, target),
                in_axes=(0, 0),
            )(times_req, ys_flat)
            mapping = likelihood._enrich_trajectory_mapping(times_req, obs_dict, target)
            return tuple(
                jnp.asarray(
                    entry.channel.model.predict(mapping, cal_map.get(entry.name), m_ts),
                    dtype=float,
                )
                for entry, m_ts in zip(likelihood.channels, meas_times, strict=True)
            )

        def _predict_jax(vector: jax.Array) -> jax.Array:
            blocks = _solve_and_predict_blocks(vector)
            flat = [blk.ravel() for blk in blocks]
            return jnp.concatenate(flat) if flat else jnp.zeros(0, dtype=float)

        def _neg_log_post_jax(vector: jax.Array) -> jax.Array:
            blocks = _solve_and_predict_blocks(vector)
            all_finite = jnp.all(
                jnp.isfinite(jnp.concatenate([jnp.asarray(b).ravel() for b in blocks]))
            )
            log_like = jnp.asarray(0.0, dtype=float)
            for pred_blk, obs_blk, n_cfg in zip(
                blocks, observed_blocks, noise_configs, strict=True
            ):
                log_like = log_like + _obs_log_likelihood(
                    obs_blk, jnp.nan_to_num(pred_blk, nan=1.0e6), n_cfg
                )
            prior_val = jnp.asarray(0.0, dtype=float)
            for position, (mean, std) in enumerate(
                zip(likelihood.prior_mean, likelihood.prior_std, strict=True)
            ):
                if mean is not None and std is not None and std > 0.0:
                    prior_val = (
                        prior_val - 0.5 * ((vector[position] - float(mean)) / float(std)) ** 2
                    )
            value = -(log_like + prior_val)
            # Steep in-JAX penalty wall for solver-failed (NaN) segments (the
            # VeryChord/lineax Newton loop can hard-raise on non-finite state
            # even with throw=False; the quadratic term keeps a gradient that
            # points optimizers/samplers back toward the stable reference).
            reference = jnp.asarray(self.reference_vector(), dtype=float)
            penalty = 1.0e13 + 1.0e6 * jnp.sum((vector - reference) ** 2)
            return jnp.where(all_finite, value, penalty)

        jit_predict = jax.jit(_predict_jax)
        jit_vag = jax.jit(jax.value_and_grad(_neg_log_post_jax))
        jit_jac = jax.jit(jax.jacrev(_predict_jax))
        self._jax_caches.set(key, (jit_predict, jit_vag, jit_jac), tracked_objects=(target,))
        return jit_predict, jit_vag, jit_jac

    def _predict_blocks(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        controls: RuntimeControls | None = None,
    ) -> list[np.ndarray]:
        runner = self.runner if self.runner is not None else _resolve_coupled_runner()
        resolved_controls = self.controls if controls is None else controls
        parameter_vector = jnp.asarray(vector, dtype=float)
        runtime_parameters = self._runtime_parameters_for(parameter_vector)
        cal_map = self._calibration_for(parameter_vector)
        trajectory = runner(
            self._graph,
            start_time=self.start_time,
            end_time=self.end_time,
            parameters=runtime_parameters,
            controls=resolved_controls,
            save_times=jnp.asarray(self.save_times),
            solver=cast(Any, self.solver),
            rtol=self.rtol,
            atol=self.atol,
            term=self._term_for(resolved_controls),
            solver_args=(parameter_vector,),
        )
        mapping = self._enrich_trajectory_mapping(
            jnp.asarray(trajectory.times_s, dtype=float),
            dict(trajectory.observables),
            resolved_controls,
        )
        blocks: list[np.ndarray] = []
        for entry in self.channels:
            predicted = entry.channel.model.predict(
                mapping, cal_map.get(entry.name), jnp.asarray(entry.channel.measurement_times_s)
            )
            blocks.append(np.asarray(jnp.asarray(predicted, dtype=float).ravel(), dtype=float))
        return blocks

    def predict(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        controls: RuntimeControls | None = None,
    ) -> np.ndarray:
        """Run the study physics and return flattened channel predictions."""
        if self.runner is None and self._graph is not None:
            try:
                jit_predict, _, _ = self._jax_kernels_for(controls)
                return np.asarray(
                    jit_predict(jnp.asarray(vector, dtype=float)),
                    dtype=float,
                )
            except (
                RuntimeError,
                ValueError,
                TypeError,
                ArithmeticError,
                NotImplementedError,
            ) as exc:
                _LOGGER.debug("fast JAX study predictor skipped (%s); falling back to runner", exc)
        blocks = self._predict_blocks(vector, controls=controls)
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=float)

    def observed_vector(self) -> np.ndarray:
        blocks = [
            np.asarray(
                entry.observed_array if entry.observed_array is not None else entry.values,
                dtype=float,
            ).ravel()
            for entry in self.channels
        ]
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=float)

    def noise_vector(self) -> np.ndarray:
        blocks: list[np.ndarray] = []
        for entry in self.channels:
            if entry.sigmas:
                blocks.append(np.asarray(entry.sigmas, dtype=float).ravel())
            else:
                n_pts = (
                    entry.observed_array.size
                    if entry.observed_array is not None
                    else len(entry.values)
                )
                blocks.append(np.full((n_pts,), float(entry.sigma), dtype=float))
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=float)

    # ------------------------------------------------------------------
    # Likelihood / posterior
    # ------------------------------------------------------------------

    def log_prior(self, vector: Sequence[float] | np.ndarray) -> float:
        total = 0.0
        for value, mean, std in zip(vector, self.prior_mean, self.prior_std, strict=True):
            if mean is None or std is None or std <= 0.0:
                continue
            total += -0.5 * float((float(value) - mean) ** 2) / float(std) ** 2
        return total

    def log_likelihood(self, vector: Sequence[float] | np.ndarray) -> float:
        predicted = self.predict(vector)
        total = 0.0
        offset = 0
        for entry in self.channels:
            obs_arr = np.asarray(
                entry.observed_array if entry.observed_array is not None else entry.values,
                dtype=float,
            ).ravel()
            size = obs_arr.size
            pred_slice = predicted[offset : offset + size]
            offset += size
            total += float(
                _obs_log_likelihood(
                    jnp.asarray(obs_arr, dtype=float),
                    jnp.asarray(pred_slice, dtype=float),
                    entry.noise_config,
                )
            )
        return total

    def negative_log_posterior(self, vector: np.ndarray) -> float:
        return -(self.log_likelihood(vector) + self.log_prior(vector))

    def map_estimate(
        self,
        *,
        method: str = "L-BFGS-B",
        maxiter: int = 100,
        x0: np.ndarray | None = None,
        use_autodiff: bool = True,
    ) -> MAPResult:
        start = self.reference_vector() if x0 is None else np.asarray(x0, dtype=float)
        scales = np.ones_like(start, dtype=float)
        if start.shape[0] > 1:
            for pos in range(start.shape[0]):
                std = self.prior_std[pos] if pos < len(self.prior_std) else None
                lo, hi = self.bounds[pos] if pos < len(self.bounds) else (None, None)
                span = (hi - lo) if (lo is not None and hi is not None and hi > lo) else None
                candidates = [max(abs(float(start[pos])) * 0.25, 0.05)]
                if std is not None and std > 0.0:
                    candidates.append(float(std))
                if span is not None:
                    candidates.append(0.25 * float(span))
                scales[pos] = max(min(candidates) if span is not None else max(candidates), 1.0e-4)
            # Keep the scale in physical units. Normalizing it to one lets
            # the first quasi-Newton trial span the entire kinetic box.
        scaled_bounds: list[tuple[float | None, float | None]] | None = None
        if self.bounds:
            scaled_bounds = [
                (
                    None if lo is None else float(lo) / float(scales[i]),
                    None if hi is None else float(hi) / float(scales[i]),
                )
                for i, (lo, hi) in enumerate(self.bounds)
            ]
        u0 = start / scales
        result = None
        gradient_backend = "finite_difference"
        fallback_reason: str | None = None
        if use_autodiff and self.runner is None and self._graph is not None:
            try:
                _, jit_vag, _ = self._jax_kernels_for(None)

                last_valid: list[tuple[np.ndarray, float] | None] = [None]
                bad_trial_count = [0]

                def _eval_vag_u(u: np.ndarray) -> tuple[float, np.ndarray]:
                    u_arr = np.asarray(u, dtype=float)
                    arr = u_arr if start.shape[0] == 1 else scales * u_arr
                    key = arr.tobytes()
                    cached = self._last_vag[0]
                    if cached is not None and cached[0] == key:
                        return cached[1], scales * cached[2]
                    try:
                        val, grad = jit_vag(jnp.asarray(arr, dtype=float))
                        val_f = float(val)
                        grad_arr = np.asarray(grad, dtype=float)
                        if not np.isfinite(val_f) or not np.all(np.isfinite(grad_arr)):
                            raise FloatingPointError("non-finite JAX study likelihood gradient")
                    except (RuntimeError, ValueError, ArithmeticError, FloatingPointError):
                        anchor = last_valid[0]
                        if anchor is not None and bad_trial_count[0] < 32:
                            bad_trial_count[0] += 1
                            anchor_x, anchor_val = anchor
                            delta = (arr - anchor_x) / scales
                            penalty_val = max(1.0e12, abs(anchor_val) * 100.0 + 1.0e12)
                            penalty_grad = np.where(np.abs(delta) > 0.0, 1.0e6 * delta, 0.0)
                            return penalty_val, penalty_grad
                        raise
                    last_valid[0] = (arr.copy(), val_f)
                    self._last_vag[0] = (key, val_f, grad_arr)
                    return val_f, scales * grad_arr

                _eval_vag_u(u0)

                def _fun(u: np.ndarray) -> float:
                    return _eval_vag_u(u)[0]

                def _jac(u: np.ndarray) -> np.ndarray:
                    return _eval_vag_u(u)[1]

                result = minimize(
                    _fun,
                    u0,
                    jac=_jac,
                    bounds=scaled_bounds,
                    method=method,
                    options={"maxiter": maxiter},
                )
                gradient_backend = "jax_autodiff"
            except (
                RuntimeError,
                ValueError,
                TypeError,
                ArithmeticError,
                NotImplementedError,
                FloatingPointError,
            ) as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
                _LOGGER.warning(
                    "JAX AD optimization unavailable (%s); falling back to finite differences",
                    fallback_reason,
                )
                result = None
        elif not use_autodiff:
            fallback_reason = "finite-difference gradient mode explicitly requested"
        else:
            fallback_reason = "custom runner overrides JAX AD path"
        if result is None:
            result = minimize(
                lambda u: self.negative_log_posterior(scales * np.asarray(u, dtype=float)),
                u0,
                bounds=scaled_bounds,
                method=method,
                options={"maxiter": maxiter},
            )
            gradient_backend = "finite_difference"
        res_x = np.asarray(result.x, dtype=float)
        opt_x = res_x if start.shape[0] == 1 else scales * res_x
        names = self.binding_names()
        parameters = {name: float(value) for name, value in zip(names, opt_x, strict=True)}
        diagnostics: dict[str, object] = {
            "log_prior": self.log_prior(opt_x),
            "slots": [binding.slot for binding in self.bindings],
            "forward_model": "coupled study execution (protocol-aware)",
            "gradient_backend": gradient_backend,
            "finite_difference_fallback": gradient_backend != "jax_autodiff",
        }
        if fallback_reason is not None and gradient_backend != "jax_autodiff":
            diagnostics["fallback_reason"] = fallback_reason
        return MAPResult(
            parameters=parameters,
            log_likelihood=float(self.log_likelihood(opt_x)),
            converged=bool(result.success),
            n_iterations=int(getattr(result, "nit", 0)),
            message=str(result.message),
            diagnostics=diagnostics,
        )

    def jacobian(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        controls: RuntimeControls | None = None,
        relative_step: float = 1.0e-4,
        diagnostics: dict[str, object] | None = None,
    ) -> np.ndarray:
        """Exact JAX AD Jacobian of flattened predictions, with reported FD fallback."""
        base = np.asarray(vector, dtype=float)
        if self.runner is None and self._graph is not None:
            try:
                _, _, jit_jac = self._jax_kernels_for(controls)
                jac = np.asarray(jit_jac(jnp.asarray(base, dtype=float)), dtype=float)
                if np.all(np.isfinite(jac)):
                    if diagnostics is not None:
                        diagnostics["gradient_backend"] = "jax_autodiff"
                    return jac
                raise FloatingPointError("non-finite JAX study Jacobian")
            except (
                RuntimeError,
                ValueError,
                TypeError,
                ArithmeticError,
                NotImplementedError,
                FloatingPointError,
            ) as exc:
                reason = f"{type(exc).__name__}: {exc}"
                _LOGGER.warning(
                    "JAX AD Jacobian unavailable (%s); falling back to central finite differences",
                    reason,
                )
                if diagnostics is not None:
                    diagnostics["gradient_backend"] = "finite_difference"
                    diagnostics["fallback_reason"] = reason
        elif diagnostics is not None:
            diagnostics["gradient_backend"] = "finite_difference"
            diagnostics["fallback_reason"] = "custom runner overrides JAX AD path"
        return self.numerical_jacobian(base, controls=controls, relative_step=relative_step)

    def numerical_jacobian(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        controls: RuntimeControls | None = None,
        relative_step: float = 1.0e-4,
    ) -> np.ndarray:
        """Central-difference Jacobian of the flattened predictions."""
        base = np.asarray(vector, dtype=float)
        n_parameters = base.shape[0]
        predicted = self.predict(base, controls=controls)
        jacobian = np.zeros((predicted.shape[0], n_parameters), dtype=float)
        for column in range(n_parameters):
            step = relative_step * max(1.0, abs(base[column]))
            plus = base.copy()
            minus = base.copy()
            plus[column] += step
            minus[column] -= step
            jacobian[:, column] = (
                self.predict(plus, controls=controls) - self.predict(minus, controls=controls)
            ) / (2.0 * step)
        return jacobian

    def laplace_covariance(
        self, vector: Sequence[float] | np.ndarray, *, jacobian: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Laplace covariance from the likelihood curvature plus priors.

        Gaussian channels with an absolute ``standard_deviation`` contribute the
        closed-form Fisher term ``J^T diag(1/sigma^2) J``; calibrated Gaussian
        channels contribute ``J_blk^T Sigma^-1 J_blk`` with their full covariance.
        Student-t, lognormal, and Poisson channels carry no constant per-point
        weight, so when any such channel is present the precision matrix is the
        Hessian of the same negative log posterior the MAP estimate optimizes
        (priors included), evaluated by symmetric differences of its exact AD
        gradient; without the JAX autodiff path this raises a clear error,
        because a diagonal-weights fallback would silently discard their
        likelihood curvature.
        """
        jac_diag: dict[str, object] = {}
        if jacobian is None:
            jac = self.jacobian(vector, diagnostics=jac_diag)
        else:
            jac = np.asarray(jacobian, dtype=float)
            jac_diag["gradient_backend"] = "explicit"
        kinds = {str(entry.noise_config.get("kind", "gaussian")).lower() for entry in self.channels}
        needs_curvature = bool(kinds & {"student_t", "lognormal", "poisson"})
        vector_arr = np.asarray(vector, dtype=float)
        if needs_curvature:
            precision = self._negative_log_posterior_hessian(vector_arr)
            precision_backend = "negative_log_posterior_gradient_fd"
        else:
            precision = self._fisher_precision(jac, kinds)
            precision_backend = "fisher_gaussian"
            for position, std in enumerate(self.prior_std):
                if std is not None and std > 0.0:
                    precision[position, position] += 1.0 / float(std) ** 2
        approximation = laplace_posterior(vector_arr, precision)
        diag = dict(approximation.diagnostics)
        diag.update(jac_diag)
        diag["laplace_precision_backend"] = precision_backend
        return approximation.covariance, diag

    def _fisher_precision(self, jac: np.ndarray, kinds: set[str]) -> np.ndarray:
        """Fisher precision for Gaussian-family channels (plus calibrated blocks)."""
        noise = self.noise_vector()
        if not kinds & {"calibrated"}:
            return cast(np.ndarray, (jac / noise[:, None]).T @ (jac / noise[:, None]))
        precision = np.zeros((jac.shape[1], jac.shape[1]), dtype=float)
        offset = 0
        for entry in self.channels:
            observed = entry.observed_array if entry.observed_array is not None else entry.values
            size = int(np.asarray(observed).size)
            block = jac[offset : offset + size]
            kind = str(entry.noise_config.get("kind", "gaussian")).lower()
            if kind == "calibrated":
                covariance = np.asarray(entry.noise_config["covariance"], dtype=float)
                precision += block.T @ np.linalg.solve(covariance, block)
            else:
                sigmas = noise[offset : offset + size]
                precision += (block / sigmas[:, None]).T @ (block / sigmas[:, None])
            offset += size
        return precision

    def _negative_log_posterior_hessian(self, vector: np.ndarray) -> np.ndarray:
        """Hessian of the negative log posterior (priors included) at ``vector``.

        Exact nested autodiff (``jax.hessian``) cannot traverse the diffrax
        adaptive solve (forward mode hits its ``custom_vjp``, and reverse-over-
        reverse hits an untransposed ``lax.while_loop``), so each Hessian column
        is the symmetric difference of the *exact* ``value_and_grad`` kernel the
        MAP estimate optimizes, evaluated with tightened solver tolerances.
        The curvature is therefore that of the exact posterior, accurate to
        O(step^2).
        """
        if self.runner is not None or self._graph is None:
            raise ValueError(
                "Laplace covariance for student_t/lognormal/poisson channels requires the "
                "JAX autodiff path (a compiled runtime graph and no custom runner); a "
                "diagonal-weights fallback would discard their likelihood curvature."
            )
        if min(float(self.rtol), float(self.atol)) > 1.0e-9:
            # Tighter solver tolerances keep gradient noise below the finite-
            # difference truncation error of the Hessian columns.
            tight = replace(
                self,
                rtol=min(float(self.rtol), 1.0e-8),
                atol=min(float(self.atol), 1.0e-10),
            )
            return tight._negative_log_posterior_hessian(vector)
        try:
            _, jit_vag, _ = self._jax_kernels_for(None)
            base = np.asarray(vector, dtype=float)
            n_parameters = base.shape[0]
            hessian = np.zeros((n_parameters, n_parameters), dtype=float)
            for column in range(n_parameters):
                step = _LAPLACE_HESSIAN_FD_RELATIVE_STEP * max(1.0, abs(float(base[column])))
                plus = base.copy()
                plus[column] += step
                minus = base.copy()
                minus[column] -= step
                _, grad_plus = jit_vag(jnp.asarray(plus, dtype=float))
                _, grad_minus = jit_vag(jnp.asarray(minus, dtype=float))
                hessian[:, column] = (
                    np.asarray(grad_plus, dtype=float) - np.asarray(grad_minus, dtype=float)
                ) / (2.0 * step)
        except (
            RuntimeError,
            ValueError,
            TypeError,
            ArithmeticError,
            NotImplementedError,
        ) as exc:
            raise ValueError(
                "the negative-log-posterior Hessian could not be evaluated for these "
                "non-Gaussian channels, so no Laplace covariance is computed; Laplace "
                "uncertainty with student_t/lognormal/poisson likelihoods is limited to "
                "JAX-differentiable studies"
            ) from exc
        if not np.all(np.isfinite(hessian)):
            raise FloatingPointError("non-finite negative-log-posterior Hessian")
        return cast(np.ndarray, 0.5 * (hessian + hessian.T))

    def posterior(self, *, maxiter: int = 100) -> PosteriorResult:
        map_result = self.map_estimate(maxiter=maxiter)
        map_vector = np.asarray(list(map_result.parameters.values()), dtype=float)
        covariance, diagnostics = self.laplace_covariance(map_vector)
        names = self.binding_names()
        marginal_std = {
            name: float(np.sqrt(max(covariance[i, i], 0.0))) for i, name in enumerate(names)
        }
        std_matrix = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.where(std_matrix > 0.0, covariance / std_matrix, 0.0)
        return PosteriorResult(
            map=map_result,
            covariance={
                names[i]: {names[j]: float(covariance[i, j]) for j in range(len(names))}
                for i in range(len(names))
            },
            marginal_std=marginal_std,
            correlation={
                names[i]: {names[j]: float(correlation[i, j]) for j in range(len(names))}
                for i in range(len(names))
            },
            diagnostics=diagnostics,
        )

    def prior_covariance(self) -> np.ndarray:
        """Diagonal prior covariance for EIG (uncertainty when no prior std)."""
        size = len(self.bindings)
        covariance = np.zeros((size, size), dtype=float)
        for position, std in enumerate(self.prior_std):
            sigma = std
            if sigma is None or sigma <= 0.0:
                reference = self.reference_vector()
                sigma = max(abs(float(reference[position])) * 0.2, 0.05)
            covariance[position, position] = float(sigma) ** 2
        return covariance


def _compile_channel(
    channel: CompiledObservationChannel,
) -> _ChannelLikelihood:
    spec = channel.spec
    if spec is None:
        raise ValueError(f"observation channel {channel.name!r} has no schema spec")
    noise = spec.noise
    raw_matrix = spec.metadata.get("matrix_values") if isinstance(spec.metadata, Mapping) else None
    if raw_matrix is not None:
        obs_arr = np.asarray(raw_matrix, dtype=float)
        if obs_arr.shape[0] != len(channel.measurement_times_s):
            raise ValueError(
                f"observation channel {channel.name!r}: matrix_values rows must align with times_s"
            )
        values = tuple(float(v) for v in obs_arr.ravel())
    else:
        if not spec.values:
            raise ValueError(f"observation channel {channel.name!r} has no measured values")
        if len(spec.values) != len(channel.measurement_times_s):
            raise ValueError(
                f"observation channel {channel.name!r}: values must align with times_s"
            )
        values = tuple(float(value) for value in spec.values)
        obs_arr = np.asarray(values, dtype=float)

    noise_config: dict[str, Any] = {"kind": noise.kind.value}
    nominal_sigmas: list[float] = []
    if noise.kind is NoiseKind.GAUSSIAN:
        if noise.standard_deviation is not None and noise.standard_deviation > 0.0:
            sigma = float(noise.standard_deviation)
            noise_config["standard_deviation"] = sigma
            nominal_sigmas = [sigma] * len(values)
        elif (
            noise.relative_standard_deviation is not None
            and noise.relative_standard_deviation > 0.0
        ):
            rel = float(noise.relative_standard_deviation)
            noise_config = {"kind": "relative_gaussian", "relative_standard_deviation": rel}
            nominal_sigmas = [max(abs(v), 1.0e-12) * rel for v in values]
            sigma = float(np.mean(nominal_sigmas)) if nominal_sigmas else 1.0
        else:
            raise ValueError(
                f"observation channel {channel.name!r}: gaussian noise requires a positive "
                "standard_deviation or relative_standard_deviation"
            )
    elif noise.kind is NoiseKind.STUDENT_T:
        if noise.standard_deviation is None or noise.standard_deviation <= 0.0:
            raise ValueError(
                f"observation channel {channel.name!r}: student_t noise requires positive standard_deviation"
            )
        sigma = float(noise.standard_deviation)
        noise_config["standard_deviation"] = sigma
        noise_config["degrees_of_freedom"] = float(noise.degrees_of_freedom or 4.0)
        nominal_sigmas = [sigma] * len(values)
    elif noise.kind is NoiseKind.LOGNORMAL:
        if noise.standard_deviation is None or noise.standard_deviation <= 0.0:
            raise ValueError(
                f"observation channel {channel.name!r}: lognormal noise requires positive standard_deviation"
            )
        sigma = float(noise.standard_deviation)
        noise_config["standard_deviation"] = sigma
        nominal_sigmas = [max(abs(v), 1.0e-12) * sigma for v in values]
    elif noise.kind is NoiseKind.POISSON:
        nominal_sigmas = [max(float(np.sqrt(max(v, 1.0))), 1.0) for v in values]
        sigma = float(np.mean(nominal_sigmas)) if nominal_sigmas else 1.0
    elif noise.kind is NoiseKind.CALIBRATED:
        raw_cov = noise.metadata.get("covariance") if isinstance(noise.metadata, Mapping) else None
        if raw_cov is None:
            raise ValueError(
                f"observation channel {channel.name!r}: calibrated noise requires noise.metadata['covariance']"
            )
        cov = np.asarray(raw_cov, dtype=float)
        noise_config["covariance"] = jnp.asarray(cov, dtype=float)
        nominal_sigmas = [float(np.sqrt(max(d, 1.0e-30))) for d in np.diag(cov)]
        sigma = float(np.mean(nominal_sigmas)) if nominal_sigmas else 1.0
    elif noise.kind is NoiseKind.NONE:
        sigma = 1.0e-6
        nominal_sigmas = [sigma] * len(values)
    else:
        raise ValueError(f"unsupported noise kind {noise.kind!r}")

    return _ChannelLikelihood(
        name=channel.name,
        channel=channel,
        values=values,
        sigma=sigma,
        sigmas=tuple(nominal_sigmas),
        observed_array=obs_arr,
        noise_config=noise_config,
    )


def _prior_from_value(raw: Any) -> tuple[float | None, float | None]:
    distribution = getattr(raw, "distribution", None)
    if distribution is not None:
        parameters = dict(getattr(distribution, "parameters", {}))
        kind = str(getattr(distribution, "kind", "")).lower()
        if kind in {"normal", "truncated_normal"}:
            mean = parameters.get("mean")
            std = parameters.get("standard_deviation")
            if mean is not None and std is not None and float(std) > 0.0:
                return float(mean), float(std)
    uncertainty = getattr(raw, "uncertainty", None)
    if uncertainty is not None and float(uncertainty) > 0.0:
        return float(raw.value), float(uncertainty)
    return None, None


def compile_study_likelihood(
    study_or_compiled: StudyDefinition | CompiledStudy,
    *,
    inference: Any = None,
    solver: str | None = None,
    allow_inconsistent_kinetics: bool = False,
) -> StudyLikelihood:
    """Build the executable study likelihood from a StudyDefinition."""

    compiled = (
        study_or_compiled
        if isinstance(study_or_compiled, CompiledStudy)
        else compile_study(study_or_compiled)
    )
    study = compiled.definition
    definition = inference if inference is not None else study.inference
    if definition is None:
        raise ValueError("study has no inference section to compile")
    if not isinstance(compiled.physical_problem, CompiledMeanfieldProblem):
        raise NotImplementedError("study likelihood currently supports meanfield problems only")
    if not compiled.graph.components:
        raise NotImplementedError("study likelihood requires at least one compiled component")
    model = compiled.physical_problem.build_model()
    reaction_labels = tuple(model.network.reaction_labels)
    surface_transition_names: tuple[str, ...] = ()
    for comp in compiled.graph.components:
        if hasattr(comp, "transitions"):
            surface_transition_names = tuple(
                getattr(tr, "name", f"transition_{idx}")
                for idx, tr in enumerate(cast(Any, comp).transitions)
            )
            break

    bindings: list[StudySlotBinding] = []
    prior_mean: list[float | None] = []
    prior_std: list[float | None] = []
    bounds: list[tuple[float | None, float | None]] = []
    ref_overrides: list[float] = []
    for name, value in definition.parameters.items():
        options = dict(getattr(definition.parameter_specs.get(name), "options", {}) or {})
        field_name, index, target, ch_name, cal_key = _resolve_binding(
            name,
            options,
            reaction_labels,
            surface_transition_names=surface_transition_names,
        )
        if target == "kinetic":
            array = getattr(compiled.physical_problem.parameters, field_name)
            if array is None:
                raise ValueError(
                    f"inference parameter {name!r}: slot {field_name}[{index}] is not active "
                    "on this model (field is None)"
                )
            if index >= array.shape[0]:
                raise IndexError(
                    f"inference parameter {name!r}: slot {field_name}[{index}] out of range "
                    f"(size {array.shape[0]})"
                )
        elif target == "surface_dynamics" and index >= len(surface_transition_names):
            raise IndexError(
                f"inference parameter {name!r}: surface transition index {index} out of range "
                f"(size {len(surface_transition_names)})"
            )
        bindings.append(
            StudySlotBinding(
                name=name,
                field_name=field_name,
                index=index,
                target=target,
                channel_name=ch_name,
                calibration_key=cal_key,
            )
        )
        ref_overrides.append(float(value.value))
        mean, std = _prior_from_value(value)
        prior_mean.append(mean)
        prior_std.append(std)
        raw_bounds = getattr(value, "bounds", None)
        bounds.append(
            (None, None) if not raw_bounds else (float(raw_bounds[0]), float(raw_bounds[1]))
        )
    if not bindings:
        raise ValueError("study inference declares no parameters")

    kinetic_slots = tuple(
        _resolve_slot_name(b.slot, compiled.physical_problem.parameters, model.network)
        for b in bindings
        if b.target == "kinetic"
    )
    if kinetic_slots:
        _check_slot_thermodynamic_consistency(
            kinetic_slots,
            compiled.physical_problem.parameters,
            model.network,
            allow_inconsistent_kinetics=allow_inconsistent_kinetics,
        )

    selected = tuple(
        definition.observation_channels
        if definition.observation_channels
        else tuple(compiled.observation_channels)
    )
    unknown = sorted(set(selected) - set(compiled.observation_channels))
    if unknown:
        raise ValueError(
            "inference references unknown observation channel(s): " + ", ".join(unknown)
        )
    channels = tuple(_compile_channel(compiled.observation_channels[name]) for name in selected)

    base_component = compiled.graph.components[0]
    if not isinstance(base_component, CompiledMeanfieldPhysicsComponent):
        raise NotImplementedError("study likelihood requires the meanfield physics component graph")
    start_time, end_time = resolve_study_time_span(
        study, physical_problem=compiled.physical_problem
    )
    save_times: set[float] = {start_time, end_time}
    for entry in channels:
        save_times.update(float(value) for value in entry.channel.measurement_times_s)
    # Causal convolution channels (e.g., DEMS) integrate over ``save_times`` via
    # trapezoidal quadrature.  When measurement times are coarser than the kernel
    # decay scale, densify each continuous protocol segment so the quadrature error
    # stays below ~1% without altering the ODE adaptive step sequence.
    kernel_scales: list[float] = []
    for entry in channels:
        model_obj = entry.channel.model
        if hasattr(model_obj, "kernel") and hasattr(model_obj, "time_constant_s"):
            kind = str(getattr(model_obj, "kernel", "exponential"))
            if kind == "exponential":
                scale = float(getattr(model_obj, "time_constant_s", 0.0))
                if scale > 0.0:
                    kernel_scales.append(scale)
            elif kind == "gamma":
                scale = float(getattr(model_obj, "gamma_scale_s", 0.0))
                if scale > 0.0:
                    kernel_scales.append(scale)
    if kernel_scales and end_time > start_time:
        min_tau = min(kernel_scales)
        target_dt = max(min_tau / 5.0, (end_time - start_time) / 200.0)
        boundaries = tuple(
            float(b)
            for b in compiled.controls.discontinuities(start_time, end_time)
            if start_time + 1.0e-15 < float(b) < end_time - 1.0e-15
        )
        split_pts = (start_time, *boundaries, end_time)
        existing = sorted(save_times)
        tol_t = 1.0e-9 * max(end_time - start_time, 1.0)
        for seg_a, seg_b in zip(split_pts, split_pts[1:], strict=False):
            n_sub = max(int(np.ceil((seg_b - seg_a) / target_dt)), 1)
            for k in range(1, n_sub):
                cand = float(seg_a + (seg_b - seg_a) * (k / n_sub))
                if all(abs(cand - t_ex) > tol_t for t_ex in existing):
                    save_times.add(cand)
                    existing.append(cand)
    ordered = tuple(sorted(save_times))
    resolved_solver = (
        ("implicit" if len(compiled.graph.components) > 1 else "explicit")
        if solver is None
        else str(solver)
    )
    return StudyLikelihood(
        study=study,
        model=model,
        base_parameters=base_component.runtime_parameters,
        controls=compiled.controls,
        bindings=tuple(bindings),
        channels=channels,
        prior_mean=tuple(prior_mean),
        prior_std=tuple(prior_std),
        bounds=tuple(bounds),
        start_time=start_time,
        end_time=end_time,
        save_times=ordered,
        solver=resolved_solver,
        _base_component=base_component,
        _graph=compiled.graph,
        _surface_transition_count=len(surface_transition_names),
        _reference_overrides=tuple(ref_overrides),
    )


def set_study_protocol_value(study: StudyDefinition, path: str, value: float) -> StudyDefinition:
    """Return a copy of ``study`` with one nested protocol path overridden."""

    parts = [segment.strip() for segment in str(path).split(".") if segment.strip()]
    if len(parts) < 3 or parts[0] != "protocols":
        raise ValueError(f"design variable path {path!r} must target protocols.<name>.<field...>")
    name = parts[1]
    if name not in study.protocols:
        raise ValueError(f"design variable path {path!r} references unknown protocol {name!r}")
    protocols = dict(study.protocols)
    protocols[name] = _replace_nested(study.protocols[name], parts[2:], value)
    return replace(study, protocols=protocols)


def _replace_nested(obj: Any, keys: Sequence[str], value: float) -> Any:
    key = keys[0]
    if len(keys) == 1:
        if isinstance(obj, Mapping):
            return {**dict(obj), key: value}
        if hasattr(obj, "__dataclass_fields__"):
            return replace(obj, **{key: value})
        raise ValueError(f"cannot set {key!r} on {type(obj).__name__}")
    child = obj[key] if isinstance(obj, Mapping) else getattr(obj, key)
    return _replace_nested_set(obj, key, _replace_nested(child, keys[1:], value))


def _replace_nested_set(obj: Any, key: str, new_child: Any) -> Any:
    if isinstance(obj, Mapping):
        return {**dict(obj), key: new_child}
    if hasattr(obj, "__dataclass_fields__"):
        return replace(obj, **{key: new_child})
    raise ValueError(f"cannot set {key!r} on {type(obj).__name__}")


def study_controls_with_overrides(
    study: StudyDefinition, values: Mapping[str, float]
) -> RuntimeControls:
    """RuntimeControls for a study with design-variable paths overridden."""

    modified = study
    for path, value in values.items():
        modified = set_study_protocol_value(modified, path, value)
    return RuntimeControls(modified.protocols)


__all__ = [
    "CoupledRunner",
    "StudyLikelihood",
    "StudySlotBinding",
    "compile_study_likelihood",
    "register_coupled_runner",
    "set_study_protocol_value",
    "study_controls_with_overrides",
]
