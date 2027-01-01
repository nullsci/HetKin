#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Linear scaling relation fitters for surface species and transition states.

Implements:
- ``LinearScalingFitter``  : fits E_ads = Σ c_i × E_descriptor_i + intercept
- ``BEPFitter``            : fits E_TS = m × ΔE_rxn + b (Brønsted-Evans-Polanyi)

Both classes produce objects that can be fed directly into
``TransitionStateScaling`` schema objects for descriptor-sweep integration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
from scipy.optimize import lsq_linear  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from hetkin.schema import ProblemDefinition

FloatArray: TypeAlias = np.ndarray

# One CatMAP-style constraint spec per coefficient:
#   "+"      -> [0, inf)          (non-negative slope)
#   "-"      -> (-inf, 0]         (non-positive slope)
#   "0"      -> exactly 0
#   None     -> unconstrained
#   "a:b"    -> closed interval [a, b]
#   numeric  -> fixed value (string or number)
#   (lo, hi) -> programmatic interval; None on either side means unbounded
ConstraintSpec: TypeAlias = str | int | float | None | tuple[float | None, float | None]

# Special constraint key inside ``LinearScalingFitter`` constraint dicts that
# targets the intercept (constant) term instead of a descriptor slope.
CONSTANT_CONSTRAINT_KEY = "intercept"


def _parse_constraint_bounds(spec: ConstraintSpec) -> tuple[float, float]:
    """Translate one CatMAP-style constraint spec into ``(lower, upper)`` bounds.

    Mirrors ``catmap.functions.parse_constraint`` semantics for a single
    coefficient (CatMAP's ``"a:b"`` syntax and fixed numeric values are
    supported, plus a tuple form for programmatic use).
    """
    if spec is None:
        return (-math.inf, math.inf)
    if isinstance(spec, tuple):
        lower, upper = spec
        lower_value = -math.inf if lower is None else float(lower)
        upper_value = math.inf if upper is None else float(upper)
        return (lower_value, upper_value)
    if isinstance(spec, str):
        normalized = spec.strip()
        if normalized == "+":
            return (0.0, math.inf)
        if normalized == "-":
            return (-math.inf, 0.0)
        if ":" in normalized:
            parts = normalized.split(":")
            if len(parts) != 2:
                raise ValueError(f"invalid interval constraint {spec!r}; expected 'a:b'")
            return (float(parts[0]), float(parts[1]))
        return (float(normalized), float(normalized))
    if isinstance(spec, (int, float)):
        value = float(spec)
        return (value, value)
    raise TypeError(f"unsupported constraint spec {spec!r}")


def _constraint_bounds_matrix(
    n_parameters: int,
    constraints: dict[int, ConstraintSpec] | None,
) -> tuple[FloatArray, FloatArray] | None:
    """Build per-column (lower, upper) bound arrays, or None when unconstrained."""
    if not constraints:
        return None
    lower = np.full(n_parameters, -np.inf, dtype=float)
    upper = np.full(n_parameters, np.inf, dtype=float)
    for column_index, spec in constraints.items():
        lower_value, upper_value = _parse_constraint_bounds(spec)
        lower[column_index] = lower_value
        upper[column_index] = upper_value
    return lower, upper


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LinearScalingResult:
    """Fitted linear scaling relation for one adsorbate species.

    Attributes
    ----------
    species:
        Name of the adsorbate being fitted.
    intercept:
        Constant offset in eV.
    coefficients:
        Dict mapping descriptor species name → slope.
    r_squared:
        Coefficient of determination (1 = perfect fit).
    rmse_ev:
        Root-mean-square error in eV.
    n_samples:
        Number of data points used in the fit.
    """

    species: str
    intercept: float
    coefficients: dict[str, float]
    r_squared: float
    rmse_ev: float
    n_samples: int

    def predict(self, descriptor_values: dict[str, float]) -> float:
        """Predict the adsorbate energy from descriptor values."""
        return self.intercept + sum(
            self.coefficients.get(d, 0.0) * v for d, v in descriptor_values.items()
        )

    def to_transition_state_scaling(self, reaction_name: str) -> object:
        """Convert to a ``TransitionStateScaling`` schema object.

        Returns a ``TransitionStateScaling`` that encodes the LSR prediction
        as an explicit TS scaling for ``reaction_name``.
        """
        from hetkin.schema.thermo import TransitionStateScaling

        return TransitionStateScaling(
            reaction=reaction_name,
            coefficients=dict(self.coefficients),
            offset_ev=self.intercept,
        )


@dataclass(slots=True)
class BEPResult:
    """Fitted Brønsted-Evans-Polanyi relation for one reaction.

    Attributes
    ----------
    reaction:
        Reaction label.
    slope:
        BEP slope (m ≈ 0–1; ~0.5 for symmetric TST).
    intercept:
        BEP intercept (eV).
    mode:
        Whether the fit is on initial state (``"initial_state"``),
        final state (``"final_state"``), or reaction energy (``"bep"``).
    r_squared:
        Coefficient of determination of the fit.
    rmse_ev:
        Root-mean-square error of the fit (eV).
    n_samples:
        Number of data points in the fit.
    """

    reaction: str
    slope: float
    intercept: float
    mode: str
    r_squared: float
    rmse_ev: float
    n_samples: int

    def predict(self, delta_e: float) -> float:
        """Predict E_TS from the energy proxy used in the fit."""
        return self.slope * delta_e + self.intercept

    def to_transition_state_scaling(
        self,
        descriptor_species: str,
    ) -> object:
        """Convert to a ``TransitionStateScaling`` anchored to one descriptor species.

        The BEP relation ``E_TS = m × E_descriptor + b`` is expressed as a
        single-coefficient TS scaling rule.
        """
        from hetkin.schema.thermo import TransitionStateScaling

        return TransitionStateScaling(
            reaction=self.reaction,
            coefficients={descriptor_species: self.slope},
            offset_ev=self.intercept,
        )


# ---------------------------------------------------------------------------
# Helper: Ordinary Least Squares with optional sign constraints
# ---------------------------------------------------------------------------


def _ols_fit(
    X: FloatArray,
    y: FloatArray,
    constraints: dict[int, ConstraintSpec] | None = None,
) -> tuple[FloatArray, float, float]:
    """Ordinary least squares with optional box constraints on coefficients.

    Parameters
    ----------
    X:
        Design matrix, shape ``(n_samples, n_features)``.  The first column
        should be an intercept column of ones.
    y:
        Target vector, shape ``(n_samples,)``.
    constraints:
        Optional dict ``{column_index: spec}`` where ``spec`` follows the
        CatMAP constraint syntax (``"+"``, ``"-"``, ``"0"``, ``None``,
        ``"a:b"``, a fixed numeric value, or a ``(lower, upper)`` tuple).
        Constrained fits use ``scipy.optimize.lsq_linear`` with the
        translated box bounds; coefficients with equal lower/upper bounds are
        held fixed.  When ``constraints`` is falsy the unconstrained
        ``np.linalg.lstsq`` result is returned unchanged.

    Returns
    -------
    (coefficients, r_squared, rmse)
    """
    n, p = X.shape
    if n < p:
        raise ValueError(
            f"Underdetermined system: {n} samples for {p} parameters. " "Provide more data points."
        )
    bounds = _constraint_bounds_matrix(p, constraints)
    if bounds is None:
        # Unconstrained OLS via least squares
        coeff, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    else:
        lower, upper = bounds
        fixed = lower == upper
        if np.all(fixed):
            coeff = lower.copy()
        else:
            # lsq_linear requires strict lb < ub per variable, so variables
            # with equal bounds are removed from the design matrix and held
            # fixed while the remaining coefficients are solved for.
            reduced_x = X[:, ~fixed]
            adjusted_y = y - X[:, fixed] @ lower[fixed]
            fitted = lsq_linear(
                reduced_x,
                adjusted_y,
                bounds=(lower[~fixed], upper[~fixed]),
            )
            coeff = np.zeros(p, dtype=float)
            coeff[fixed] = lower[fixed]
            coeff[~fixed] = fitted.x

    y_pred = X @ coeff
    residuals = y - y_pred
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-14 else 1.0
    rmse = float(np.sqrt(ss_res / n))
    return coeff, r2, rmse


# ---------------------------------------------------------------------------
# LinearScalingFitter
# ---------------------------------------------------------------------------


class LinearScalingFitter:
    """Fit linear scaling relations: E_ads = Σ slope_i × E_descriptor_i + intercept.

    Based on Abild-Pedersen et al. (2007), Chem. Rev.

    Parameters
    ----------
    descriptor_names:
        Ordered list of descriptor species names (column labels in data).
    constraints:
        Optional ``{descriptor_name: spec}`` constraints on slopes, where
        ``spec`` follows the CatMAP constraint syntax (``"+"``, ``"-"``,
        ``"0"``, ``None``, ``"a:b"``, a fixed numeric value, or a
        ``(lower, upper)`` tuple).  The special key
        :data:`CONSTANT_CONSTRAINT_KEY` (``"intercept"``) constrains the
        constant term.

    Example
    -------
    >>> fitter = LinearScalingFitter(descriptor_names=["E_CO*", "E_O*"])
    >>> result = fitter.fit_one(
    ...     "OH*",
    ...     descriptor_values={"E_CO*": [-1.2, -0.8, -0.5], "E_O*": [-0.6, -0.4, -0.1]},
    ...     adsorbate_energies=[-0.9, -0.6, -0.2],
    ... )
    """

    def __init__(
        self,
        descriptor_names: Sequence[str],
        constraints: dict[str, ConstraintSpec] | None = None,
    ) -> None:
        self.descriptor_names = list(descriptor_names)
        self.constraints = dict(constraints or {})

    def fit_one(
        self,
        species: str,
        descriptor_values: dict[str, Sequence[float]],
        adsorbate_energies: Sequence[float],
        *,
        constraints: dict[str, ConstraintSpec] | None = None,
    ) -> LinearScalingResult:
        """Fit the LSR for a single adsorbate species.

        Parameters
        ----------
        species:
            Name of the adsorbate to fit.
        descriptor_values:
            Dict ``{descriptor_name: [E1, E2, ...]}`` with one value per
            data point (material) for each descriptor.
        adsorbate_energies:
            Adsorption energies of ``species`` for the same materials.
        constraints:
            Optional per-call ``{descriptor_name: spec}`` constraints that
            are merged over (and take precedence over) the instance-level
            constraints.  The special key ``"intercept"`` constrains the
            constant term.
        """
        y = np.asarray(adsorbate_energies, dtype=float)
        n = len(y)
        if n < 2:
            raise ValueError("At least 2 data points are required for a linear fit.")

        # Build design matrix [1, E_d1, E_d2, ...]
        columns: list[FloatArray] = [np.ones(n, dtype=float)]
        for d in self.descriptor_names:
            if d not in descriptor_values:
                raise KeyError(f"descriptor {d!r} not in descriptor_values")
            cols = np.asarray(descriptor_values[d], dtype=float)
            if len(cols) != n:
                raise ValueError(f"descriptor {d!r} has {len(cols)} values but target has {n}")
            columns.append(cols)
        X = np.column_stack(columns)

        # Map constraint names to column indices (0 = intercept, 1..n_desc = descriptors)
        merged_constraints = {**self.constraints, **(constraints or {})}
        col_constraints: dict[int, ConstraintSpec] | None = None
        if merged_constraints:
            col_constraints = {}
            for name, spec in merged_constraints.items():
                if name == CONSTANT_CONSTRAINT_KEY:
                    col_constraints[0] = spec
                elif name in self.descriptor_names:
                    col_constraints[self.descriptor_names.index(name) + 1] = spec

        coeff, r2, rmse = _ols_fit(X, y, col_constraints)
        return LinearScalingResult(
            species=species,
            intercept=float(coeff[0]),
            coefficients={d: float(coeff[i + 1]) for i, d in enumerate(self.descriptor_names)},
            r_squared=r2,
            rmse_ev=rmse,
            n_samples=n,
        )

    def fit(
        self,
        descriptor_values: dict[str, Sequence[float]],
        adsorbate_energies: dict[str, Sequence[float]],
    ) -> dict[str, LinearScalingResult]:
        """Fit LSRs for multiple adsorbate species simultaneously.

        Parameters
        ----------
        descriptor_values:
            Dict ``{descriptor_name: [E_mat_1, E_mat_2, ...]}``.
        adsorbate_energies:
            Dict ``{adsorbate_name: [E_mat_1, E_mat_2, ...]}``.
        """
        return {
            species: self.fit_one(species, descriptor_values, energies)
            for species, energies in adsorbate_energies.items()
        }


# ---------------------------------------------------------------------------
# BEPFitter
# ---------------------------------------------------------------------------


class BEPFitter:
    """Fit Brønsted-Evans-Polanyi relations: E_TS = m × E_proxy + b.

    The energy proxy can be:
    - ``"initial_state"`` : E_proxy = E_IS (initial state energy)
    - ``"final_state"``   : E_proxy = E_FS (final state energy)
    - ``"bep"``           : E_proxy = ΔE_rxn = E_FS - E_IS (reaction energy)

    Parameters
    ----------
    reaction:
        Reaction label stored in the result.
    mode:
        Which energy proxy to use for the x-axis of the BEP plot.

    Example
    -------
    >>> fitter = BEPFitter(reaction="N2_dissociation", mode="bep")
    >>> result = fitter.fit(
    ...     initial_state_energies=[0.0, 0.1, 0.2],
    ...     transition_state_energies=[0.5, 0.7, 0.9],
    ...     final_state_energies=[-0.3, -0.1, 0.1],
    ... )
    """

    def __init__(self, reaction: str = "reaction", mode: str = "bep") -> None:
        if mode not in {"initial_state", "final_state", "bep"}:
            raise ValueError(f"mode must be 'initial_state', 'final_state', or 'bep'; got {mode!r}")
        self.reaction = reaction
        self.mode = mode

    def fit(
        self,
        initial_state_energies: Sequence[float],
        transition_state_energies: Sequence[float],
        final_state_energies: Sequence[float] | None = None,
    ) -> BEPResult:
        """Fit the BEP relation.

        Parameters
        ----------
        initial_state_energies:
            IS energies in eV (per material).
        transition_state_energies:
            TS (activation) energies in eV (per material).
        final_state_energies:
            FS energies in eV.  Required when ``mode != "initial_state"``.
        """
        e_is = np.asarray(initial_state_energies, dtype=float)
        e_ts = np.asarray(transition_state_energies, dtype=float)
        n = len(e_is)
        if len(e_ts) != n:
            raise ValueError("initial_state and transition_state arrays must have the same length")

        if self.mode == "initial_state":
            proxy = e_is
        else:
            if final_state_energies is None:
                raise ValueError(f"final_state_energies required for mode={self.mode!r}")
            e_fs = np.asarray(final_state_energies, dtype=float)
            if len(e_fs) != n:
                raise ValueError("final_state array length mismatch")
            proxy = e_fs if self.mode == "final_state" else (e_fs - e_is)

        X = np.column_stack([np.ones(n), proxy])
        coeff, r2, rmse = _ols_fit(X, e_ts)
        return BEPResult(
            reaction=self.reaction,
            slope=float(coeff[1]),
            intercept=float(coeff[0]),
            mode=self.mode,
            r_squared=r2,
            rmse_ev=rmse,
            n_samples=n,
        )


def project_transition_state_scaling(
    problem: ProblemDefinition,
    *,
    basis: Literal["initial_state", "final_state", "bep"] = "initial_state",
    energy_basis: Literal["free_energy", "electronic"] = "free_energy",
    tolerance_ev: float = 1.0e-4,
    override_existing: bool = False,
) -> ProblemDefinition:
    """Project reversible reaction kinetics onto unified linear TS scaling rules.

    Unlike naive electronic-only TS projections that break detailed balance on
    gas-involving steps whenever gas free-energy models (``IdealGasThermo``,
    ``ShomateGasThermo``, ``JanafGasThermo``, ``FixedEntropyGasThermo``) are
    active, this helper resolves the complete thermodynamic free-energy vector
    ``G(T_ref) = E_raw + G_corr(T_ref)`` at compile conditions and anchors each
    projected :class:`~hetkin.schema.thermo.TransitionStateScaling` rule
    consistently in either ``"free_energy"`` or ``"electronic"`` coordinates.
    """
    import jax.numpy as jnp

    from hetkin.compile.compiler import _require_concrete_conditions, compile_meanfield_problem
    from hetkin.compile.diagnostics import explicit_detailed_balance_entries
    from hetkin.core.thermo import activation_barriers
    from hetkin.schema.thermo import TransitionStateScaling

    if basis not in {"initial_state", "final_state", "bep"}:
        raise ValueError(f"basis must be 'initial_state', 'final_state', or 'bep'; got {basis!r}")
    if energy_basis not in {"free_energy", "electronic"}:
        raise ValueError(
            f"energy_basis must be 'free_energy' or 'electronic'; got {energy_basis!r}"
        )

    compiled = compile_meanfield_problem(problem)
    network = compiled.network
    temperature_k = float(_require_concrete_conditions(compiled.definition).temperature_k)
    runtime_params = compiled.build_runtime_parameters(temperature_k=temperature_k)
    db_entries = explicit_detailed_balance_entries(
        compiled.definition,
        network=network,
        parameters=runtime_params,
        temperature_k=temperature_k,
        reaction_kinetics=compiled.definition.thermo.reaction_kinetics,
    )
    inconsistent = [entry for entry in db_entries if entry.residual > tolerance_ev]
    if inconsistent:
        details = ", ".join(
            f"{entry.reaction} (|d_ln_Keq|={entry.residual:.4g})" for entry in inconsistent
        )
        raise ValueError(
            "cannot project inconsistent explicit forward/reverse kinetics with gas/surface "
            f"thermo corrections at {temperature_k:g} K: {details}"
        )

    zero_covs = jnp.zeros((network.n_species,), dtype=float)
    forward_barriers = np.asarray(
        activation_barriers(network, runtime_params, zero_covs),
        dtype=float,
    )
    g_species = np.asarray(runtime_params.species_energies, dtype=float)
    corr_species = np.asarray(
        (
            runtime_params.species_thermo_correction
            if runtime_params.species_thermo_correction is not None
            else np.zeros_like(g_species)
        ),
        dtype=float,
    )
    raw_species = g_species - corr_species
    species_index = {name: idx for idx, name in enumerate(network.species_names)}
    reaction_index = {name: idx for idx, name in enumerate(network.reaction_labels)}
    basis_species = g_species if energy_basis == "free_energy" else raw_species

    existing_ts = {item.reaction: item for item in problem.thermo.transition_state_scaling}
    projected_map = dict(existing_ts)
    projected_reactions: set[str] = set()

    for rxn in problem.chemistry.reactions:
        if not rxn.reversible:
            continue
        if rxn.name in existing_ts and not override_existing:
            continue
        rxn_idx = reaction_index[rxn.name]
        g_is = sum(
            float(term.coefficient) * g_species[species_index[term.species]]
            for term in rxn.reactants
        )
        g_ts_target = g_is + float(forward_barriers[rxn_idx])

        coeffs: dict[str, float] = {}
        if basis == "initial_state":
            for term in rxn.reactants:
                coeffs[term.species] = coeffs.get(term.species, 0.0) + float(term.coefficient)
        elif basis == "final_state":
            for term in rxn.products:
                coeffs[term.species] = coeffs.get(term.species, 0.0) + float(term.coefficient)
        else:
            for term in rxn.reactants:
                coeffs[term.species] = coeffs.get(term.species, 0.0) + 0.5 * float(term.coefficient)
            for term in rxn.products:
                coeffs[term.species] = coeffs.get(term.species, 0.0) + 0.5 * float(term.coefficient)

        coeffs = {sp: coeff for sp, coeff in coeffs.items() if abs(coeff) > 0.0}
        if not coeffs:
            continue
        linear_part = sum(coeff * basis_species[species_index[sp]] for sp, coeff in coeffs.items())
        offset_ev = float(g_ts_target - linear_part)
        projected_map[rxn.name] = TransitionStateScaling(
            reaction=rxn.name,
            coefficients=coeffs,
            offset_ev=offset_ev,
            energy_basis=energy_basis,
            metadata={
                "basis": f"unified_{basis}_projection",
                "energy_basis": energy_basis,
                "reference_temperature_k": temperature_k,
            },
        )
        projected_reactions.add(rxn.name)

    updated_kinetics = tuple(
        replace(item, reverse_barrier_ev=None) if item.reaction in projected_reactions else item
        for item in problem.thermo.reaction_kinetics
    )
    updated_ts = tuple(
        projected_map[rxn.name] for rxn in problem.chemistry.reactions if rxn.name in projected_map
    )
    for name, item in projected_map.items():
        if name not in {rxn.name for rxn in problem.chemistry.reactions}:
            updated_ts = (*updated_ts, item)
    updated_thermo = replace(
        problem.thermo,
        reaction_kinetics=updated_kinetics,
        transition_state_scaling=updated_ts,
    )
    return replace(problem, thermo=updated_thermo)
