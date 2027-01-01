"""Transient inference: fit parameters to time-resolved (pulse) data.

A :class:`TransientInferenceProblem` is the transient counterpart of
:class:`~hetkin.inference.problem.InferenceProblem`: instead of a single
steady-state observable, it fits a *time series* of observables (e.g. the
Faradaic current during a potential pulse) to a transient mean-field
integration.

The log-likelihood is a Gaussian over the whole trajectory::

    L(p) = -0.5 * sum_t sum_k ( (y_pred_k(t) - y_obs_k(t))^2 / noise_k^2 )

Gradients of the transient objective are computed by reverse-mode automatic
differentiation through the discretized time-stepping map of the ODE solver
(discretize-then-optimize), compiled as ``jax.jit(jax.value_and_grad(...))``.
This is the discretize-then-optimize route and must not be confused with the
implicit-function-theorem gradient, which applies only to algebraic steady
states. A central finite-difference fallback remains available for solver
paths that are not traceable; a continuous (optimize-then-discretize)
adjoint is deliberately not implemented.

Solve failures are not exceptions on the sampling path: when an integration
cannot complete (e.g. a step budget is exhausted inside a warmup phase),
``sample_posterior`` maps the sample to a ``-inf`` log density so the Markov
chain rejects it instead of crashing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass, field
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters
from hetkin.meanfield import MicrokineticModel
from hetkin.observations.channels import ChannelObservationModel

from .laplace import laplace_posterior
from .mcmc import SamplingResult, sample_hmc, sample_nuts
from .problem import (
    GaussianPrior,
    InferenceProblem,
    MAPResult,
    PosteriorResult,
    _build_parameters_for_slots,
    _noise_vector_for_names,
    _parse_and_validate_slots,
    _protocol_aware_parameters,
    _reference_vector_for_slots,
    _resolve_gaussian_priors,
    _ResolvedSlot,
    _slot_names_for_slots,
)
from .protocol import ExperimentProtocol


@dataclass
class TransientInferenceProblem:
    """Fit model parameters to a time-resolved observable series.

    Parameters
    ----------
    model:
        A compiled mean-field :class:`~hetkin.meanfield.model.MicrokineticModel`.
    protocol:
        The experimental conditions (temperature, gas pressures).
    observation:
        The explicit observation operator (rate / current / coverage channels).
    data:
        Observed time series, keyed by observable name. Each value is a sequence
        of length ``num_points``.
    noise_std:
        Observation noise standard deviation(s) (scalar or per-observable).
    parameter_slots:
        Which parameters to estimate.
    final_time:
        Total integration time (s).
    num_points:
        Number of time samples (must match the data length).
    initial_coverages:
        Initial adsorbate coverages (defaults to empty surface).
    base_parameters:
        Reference :class:`ThermoKineticParameters`; defaults to
        ``model.build_runtime_parameters(protocol.temperature_k)``.
    """

    model: MicrokineticModel
    protocol: ExperimentProtocol
    observation: ChannelObservationModel
    data: Mapping[str, object]
    noise_std: float | Mapping[str, float] = 1.0
    parameter_slots: tuple[str, ...] = ()
    final_time: float = 1.0e-6
    num_points: int = 64
    initial_coverages: Mapping[str, float] | None = None
    base_parameters: ThermoKineticParameters | None = None
    prior: GaussianPrior | Mapping[str, tuple[float, float]] | None = None
    prior_mean: float | Mapping[str, float] | Sequence[float | None] | None = None
    prior_std: float | Mapping[str, float] | Sequence[float | None] | None = None
    gradient_mode: str = "auto"
    gradient_diagnostics: dict[str, object] = field(default_factory=dict, init=False)
    _slots: tuple[_ResolvedSlot, ...] = field(default=(), init=False)
    _prior_means: tuple[float | None, ...] = field(default=(), init=False)
    _prior_stds: tuple[float | None, ...] = field(default=(), init=False)
    _compiled_cache: tuple[tuple[object, ...], Any, Any] | None = field(
        default=None, init=False, repr=False
    )
    _last_vag: tuple[bytes, float, np.ndarray] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.final_time <= 0.0:
            raise ValueError(f"final_time must be positive, got {self.final_time}")
        if self.num_points < 2:
            raise ValueError(f"num_points must be >= 2, got {self.num_points}")
        if self.gradient_mode not in {"auto", "jax", "finite_difference"}:
            raise ValueError("gradient_mode must be 'auto', 'jax', or 'finite_difference'")
        if self.base_parameters is None:
            self.base_parameters = self.model.build_runtime_parameters(
                temperature=self.protocol.temperature_k
            )
        self._slots = _parse_and_validate_slots(
            self.parameter_slots,
            self.base_parameters,
            owner_name="TransientInferenceProblem",
        )
        for name in self.observation.names():
            if name not in self.data:
                raise KeyError(f"data is missing observable {name!r}")
            series = cast(Sized, self.data[name])
            if len(series) != self.num_points:
                raise ValueError(
                    f"data[{name!r}] has length {len(series)}, expected {self.num_points}"
                )
        if self.prior is not None or self.prior_mean is not None or self.prior_std is not None:
            self._prior_means, self._prior_stds = _resolve_gaussian_priors(
                self.slot_names(),
                self.reference_vector(),
                prior=self.prior,
                prior_mean=self.prior_mean,
                prior_std=self.prior_std,
            )
        else:
            n_slots = len(self.parameter_slots)
            self._prior_means = (None,) * n_slots
            self._prior_stds = (None,) * n_slots

    @property
    def has_prior(self) -> bool:
        return any(std is not None for std in self._prior_stds)

    # ------------------------------------------------------------------
    # Reuse the steady-state problem's parameter bookkeeping.
    # ------------------------------------------------------------------

    def _steady(self) -> InferenceProblem:
        """A steady-state problem sharing the parameter slots (for bookkeeping)."""
        return InferenceProblem(
            model=self.model,
            protocol=self.protocol,
            observation=self.observation,
            data={name: 0.0 for name in self.observation.names()},
            noise_std=self.noise_std,
            parameter_slots=self.parameter_slots,
            base_parameters=self.base_parameters,
        )

    def reference_vector(self) -> np.ndarray:
        return _reference_vector_for_slots(self.base_parameters, self._slots)

    def slot_names(self) -> tuple[str, ...]:
        return _slot_names_for_slots(self._slots)

    def build_parameters(self, vector: jax.Array) -> ThermoKineticParameters:
        return _build_parameters_for_slots(self.base_parameters, self._slots, vector)

    def _noise_vector(self) -> jax.Array:
        return _noise_vector_for_names(self.noise_std, self.observation.names())

    # ------------------------------------------------------------------
    # Forward model + likelihood
    # ------------------------------------------------------------------

    def predict_observables(self, vector: jax.Array) -> jax.Array:
        """Integrate the transient and evaluate ``H_k`` at every time sample.

        Returns a matrix of shape ``(num_points, n_observables)``. For an
        electrochemical model with a protocol potential, the potential shifts
        are re-applied to the slot-resolved parameters (see
        :func:`hetkin.inference.problem._protocol_aware_parameters`).
        """
        from hetkin.analysis.sensitivity import _resolve_gas_pressures

        params = _protocol_aware_parameters(
            self.model, self.protocol, self.build_parameters(vector)
        )
        temperature = self.protocol.temperature_k
        gas_pressures = _resolve_gas_pressures(self.model, self.protocol.gas_partial_pressures)
        solution = self.model.integrate_transient(
            final_time=self.final_time,
            num_points=self.num_points,
            initial_coverages=self.initial_coverages,
            parameters=params,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        adsorbate_names = tuple(
            self.model.network.species_names[idx] for idx in self.model.adsorbate_indices
        )
        reaction_labels = tuple(self.model.network.reaction_labels)
        # Vectorized observable evaluation across time samples keeps XLA trace compact.
        return cast(
            jax.Array,
            jax.vmap(
                lambda rates_t, cov_t: self.observation.predict(
                    net_rates=rates_t,
                    reaction_labels=reaction_labels,
                    coverages=cov_t,
                    adsorbate_names=adsorbate_names,
                )
            )(solution.net_rates, solution.adsorbate_coverages),
        )

    def _raw_log_likelihood(self, vector: jax.Array) -> jax.Array:
        """Untyped pure-JAX log-likelihood suitable for jitting and autodiff."""
        predicted = self.predict_observables(vector)  # (num_points, n_obs)
        observed = jnp.stack(
            [jnp.asarray(self.data[name], dtype=float) for name in self.observation.names()],
            axis=1,
        )  # (num_points, n_obs)
        noise = self._noise_vector()  # (n_obs,)
        residual = predicted - observed
        return -0.5 * jnp.sum(
            residual**2 / noise[None, :] ** 2
        ) - 0.5 * self.num_points * jnp.sum(jnp.log(2.0 * jnp.pi * noise**2))

    def _ensure_compiled(self) -> tuple[Any, Any]:
        key = (
            float(self.final_time),
            int(self.num_points),
            tuple(self.parameter_slots),
            self.observation.names(),
        )
        if self._compiled_cache is None or self._compiled_cache[0] != key:
            compiled_ll = jax.jit(self._raw_log_likelihood)
            compiled_vag = jax.jit(jax.value_and_grad(self._raw_log_likelihood))
            self._compiled_cache = (key, compiled_ll, compiled_vag)
            self._last_vag = None
        return self._compiled_cache[1], self._compiled_cache[2]

    def log_likelihood(self, vector: jax.Array) -> jax.Array:
        """Gaussian log-likelihood over the whole trajectory."""
        if isinstance(vector, jax.core.Tracer):
            return self._raw_log_likelihood(vector)
        compiled_ll, _ = self._ensure_compiled()
        return cast(jax.Array, compiled_ll(jnp.asarray(vector, dtype=float)))

    def _eval_value_and_grad(self, vector: np.ndarray) -> tuple[float, np.ndarray]:
        arr = np.asarray(vector, dtype=float)
        key = arr.tobytes()
        if self._last_vag is not None and self._last_vag[0] == key:
            return self._last_vag[1], self._last_vag[2]
        _, compiled_vag = self._ensure_compiled()
        value, grad = compiled_vag(jnp.asarray(arr, dtype=float))
        val_f = float(value)
        grad_arr = np.asarray(grad, dtype=float)
        if not np.all(np.isfinite(grad_arr)) or not np.isfinite(val_f):
            raise FloatingPointError("JAX gradient contained non-finite values")
        self._last_vag = (key, val_f, grad_arr)
        return val_f, grad_arr

    def negative_log_likelihood(self, vector: np.ndarray) -> float:
        return float(-self.log_likelihood(jnp.asarray(vector, dtype=float)))

    def log_prior(self, vector: jax.Array) -> jax.Array:
        total = jnp.asarray(0.0, dtype=float)
        for idx, (mean, std) in enumerate(zip(self._prior_means, self._prior_stds, strict=True)):
            if mean is not None and std is not None and std > 0.0:
                z = (vector[idx] - float(mean)) / float(std)
                total = total - 0.5 * (z * z + jnp.log(2.0 * jnp.pi * float(std) ** 2))
        return total

    def log_posterior(self, vector: jax.Array) -> jax.Array:
        return self.log_likelihood(vector) + self.log_prior(vector)

    def negative_log_posterior(self, vector: np.ndarray) -> float:
        arr = jnp.asarray(vector, dtype=float)
        return float(-(self.log_likelihood(arr) + self.log_prior(arr)))

    def _prior_gradient(self, vector: np.ndarray) -> np.ndarray:
        grad = np.zeros(len(self.parameter_slots), dtype=float)
        for idx, (mean, std) in enumerate(zip(self._prior_means, self._prior_stds, strict=True)):
            if mean is not None and std is not None and std > 0.0:
                grad[idx] = -(float(vector[idx]) - float(mean)) / (float(std) ** 2)
        return grad

    def _prior_precision(self) -> np.ndarray:
        n = len(self.parameter_slots)
        prec = np.zeros((n, n), dtype=float)
        for idx, std in enumerate(self._prior_stds):
            if std is not None and std > 0.0:
                prec[idx, idx] = 1.0 / (float(std) ** 2)
        return prec

    def log_posterior_gradient(self, vector: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, self.log_likelihood_gradient(vector) + self._prior_gradient(vector))

    def _finite_difference_gradient(self, vector: np.ndarray) -> np.ndarray:
        """Central finite-difference fallback for non-traceable solver paths."""
        gradient = np.zeros_like(vector)
        for i in range(vector.shape[0]):
            step = 1.0e-5 * max(1.0, abs(vector[i]))
            plus = vector.copy()
            plus[i] += step
            minus = vector.copy()
            minus[i] -= step
            gradient[i] = float(
                (self.log_likelihood(jnp.asarray(plus)) - self.log_likelihood(jnp.asarray(minus)))
                / (2.0 * step)
            )
        return gradient

    def log_likelihood_gradient(self, vector: np.ndarray) -> np.ndarray:
        """Differentiate with JAX when traceable, otherwise report an FD fallback."""
        if self.gradient_mode != "finite_difference":
            try:
                _, gradient = self._eval_value_and_grad(vector)
                self.gradient_diagnostics = {
                    "method": "jax_reverse_mode",
                    "finite_difference_fallback": False,
                    "adjoint": False,
                }
                return cast(np.ndarray, gradient.copy())
            except (RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
                if self.gradient_mode == "jax":
                    raise RuntimeError("transient model path is not JAX differentiable") from exc
                reason = f"{type(exc).__name__}: {exc}"
        else:
            reason = "finite-difference mode requested"
        gradient = self._finite_difference_gradient(np.asarray(vector, dtype=float))
        self.gradient_diagnostics = {
            "method": "central_finite_difference",
            "finite_difference_fallback": True,
            "adjoint": False,
            "reason": reason,
        }
        return gradient

    # ------------------------------------------------------------------
    # MAP + posterior (reuse the steady-state optimisation logic).
    # ------------------------------------------------------------------

    def map_estimate(
        self,
        *,
        method: str = "L-BFGS-B",
        maxiter: int = 200,
        x0: np.ndarray | None = None,
        **kwargs: object,
    ) -> MAPResult:
        from scipy.optimize import minimize  # type: ignore[import-untyped]

        start = self.reference_vector() if x0 is None else np.asarray(x0, dtype=float)
        mode_tag = "map" if self.has_prior else "mle"
        if self.gradient_mode != "finite_difference":
            try:
                self._eval_value_and_grad(start)
                self.gradient_diagnostics = {
                    "method": "jax_reverse_mode",
                    "finite_difference_fallback": False,
                    "adjoint": False,
                }

                def _neg_value(v: np.ndarray) -> float:
                    val_ll, _ = self._eval_value_and_grad(v)
                    return -(val_ll + float(self.log_prior(jnp.asarray(v, dtype=float))))

                def _neg_grad(v: np.ndarray) -> np.ndarray:
                    _, grad_ll = self._eval_value_and_grad(v)
                    return cast(np.ndarray, -(grad_ll + self._prior_gradient(v)))

                result = minimize(
                    _neg_value,
                    start,
                    jac=_neg_grad,
                    method=method,
                    options={"maxiter": maxiter},
                )
            except (RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
                if self.gradient_mode == "jax":
                    raise RuntimeError("transient model path is not JAX differentiable") from exc
                result = minimize(
                    self.negative_log_posterior,
                    start,
                    jac=lambda v: -self.log_posterior_gradient(v),
                    method=method,
                    options={"maxiter": maxiter},
                )
        else:
            result = minimize(
                self.negative_log_posterior,
                start,
                jac=lambda v: -self.log_posterior_gradient(v),
                method=method,
                options={"maxiter": maxiter},
            )
        names = self.slot_names()
        parameters = {name: float(value) for name, value in zip(names, result.x, strict=True)}
        diagnostics = dict(self.gradient_diagnostics)
        diagnostics["prior_configured"] = self.has_prior
        diagnostics["objective_mode"] = mode_tag
        diagnostics["log_prior"] = float(self.log_prior(jnp.asarray(result.x, dtype=float)))
        return MAPResult(
            parameters=parameters,
            log_likelihood=float(self.log_likelihood(jnp.asarray(result.x, dtype=float))),
            converged=bool(result.success),
            n_iterations=int(result.nit),
            message=str(result.message),
            diagnostics=diagnostics,
        )

    def posterior(self, *, maxiter: int = 200) -> PosteriorResult:
        """Laplace Hessian posterior combining data Fisher/Hessian with prior precision."""
        map_result = self.map_estimate(maxiter=maxiter)
        map_vector = np.asarray(list(map_result.parameters.values()), dtype=float)
        step = 1.0e-4 * np.maximum(1.0, np.abs(map_vector))
        n = map_vector.shape[0]
        hessian = np.zeros((n, n), dtype=float)
        for i in range(n):
            ei = np.zeros(n)
            ei[i] = step[i]
            hessian[i, :] = self.log_posterior_gradient(map_vector + ei)
            hessian[i, :] -= self.log_posterior_gradient(map_vector - ei)
            hessian[i, :] /= 2.0 * step[i]
        # The Hessian of the log-posterior is negative semi-definite; use scale-aware Laplace.
        laplace = laplace_posterior(map_vector, -hessian)
        covariance = laplace.covariance
        names = self.slot_names()
        marginal_std = {
            name: float(np.sqrt(max(covariance[i, i], 0.0))) for i, name in enumerate(names)
        }
        std_matrix = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.where(std_matrix > 0.0, covariance / std_matrix, 0.0)
        diagnostics = dict(laplace.diagnostics)
        diagnostics["prior_configured"] = self.has_prior
        diagnostics["objective_mode"] = "map" if self.has_prior else "mle"
        return PosteriorResult(
            map=map_result,
            covariance={
                names[i]: {names[j]: float(covariance[i, j]) for j in range(n)} for i in range(n)
            },
            marginal_std=marginal_std,
            correlation={
                names[i]: {names[j]: float(correlation[i, j]) for j in range(n)} for i in range(n)
            },
            diagnostics=diagnostics,
        )

    def sample_posterior(
        self,
        *,
        sampler: str = "nuts",
        n_samples: int = 1000,
        warmup: int = 500,
        seed: int = 0,
        initial_position: np.ndarray | Sequence[float] | None = None,
        start_maxiter: int = 50,
        **sampler_kwargs: Any,
    ) -> SamplingResult:
        """Draw from the transient posterior with HMC or NUTS.

        Thin wrapper over :func:`hetkin.inference.mcmc.sample_nuts` /
        :func:`hetkin.inference.mcmc.sample_hmc` wired to this problem's
        log-posterior and its compiled value-and-gradient path.
        """

        if sampler not in {"nuts", "hmc"}:
            raise ValueError(f"sampler must be 'nuts' or 'hmc', got {sampler!r}")
        if initial_position is not None:
            start = np.asarray(initial_position, dtype=float)
        else:
            start = np.asarray(
                list(self.map_estimate(maxiter=start_maxiter).parameters.values()), dtype=float
            )

        # Sampling must survive failed forward solves: map a failed or
        # non-finite evaluation to a -inf log density (and a zero gradient, so
        # the leapfrog step is rejected) instead of raising and killing the
        # whole chain mid-warmup.
        def log_prob(x: np.ndarray) -> float:
            try:
                value = float(self.log_posterior(jnp.asarray(x, dtype=float)))
            except (FloatingPointError, RuntimeError, ValueError, TypeError, ArithmeticError):
                return float("-inf")
            return value if np.isfinite(value) else float("-inf")

        def grad_log_prob(x: np.ndarray) -> np.ndarray:
            try:
                gradient = np.asarray(
                    self.log_posterior_gradient(np.asarray(x, dtype=float)), dtype=float
                )
            except (FloatingPointError, RuntimeError, ValueError, TypeError, ArithmeticError):
                return np.zeros(np.asarray(x, dtype=float).shape, dtype=float)
            return (
                np.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)
                if not np.all(np.isfinite(gradient))
                else gradient
            )

        if sampler == "nuts":
            return sample_nuts(
                log_prob,
                start,
                grad_log_prob=grad_log_prob,
                n_samples=n_samples,
                warmup=warmup,
                seed=seed,
                **sampler_kwargs,
            )
        return sample_hmc(
            log_prob,
            start,
            grad_log_prob=grad_log_prob,
            n_samples=n_samples,
            warmup=warmup,
            seed=seed,
            **sampler_kwargs,
        )
