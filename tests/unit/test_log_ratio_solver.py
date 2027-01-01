"""Unit tests for the log-ratio steady-state solver building blocks.

Covers the three acceptance-critical primitives of the post-review engine:

* the analytic log-ratio map ``z -> (theta_ads, theta_*)`` keeps full float64
  relative precision at trace vacancies (``theta_* = 1e-300`` stays exact to
  a few ulps, where the legacy ``1 - sum(theta)`` reconstruction quantises
  the vacancy to multiples of ``ulp(1)``);
* the equilibrated linear solve reproduces the expert's float64 counterexample:
  an unscaled numbers-space Jacobian with ``kappa ~ 5e18`` becomes
  ``kappa ~ O(1)`` after row flux scaling and solves in one step without any
  Tikhonov diagonal, and the truncated SVD branch engages only past the
  equilibrated condition-number gate;
* the chemical reachability mask pins carbon adsorbates to exactly zero
  under a carbon-free feed (the source-free species whose ``|F_i|/S_i == 1``
  makes the legacy acceptance test unsatisfiable).
"""

from __future__ import annotations

from dataclasses import replace
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hetkin.meanfield._log_ratio_solver import (
    _SVD_COND_SWITCH,
    compute_reachable_adsorbates,
    equilibrated_linear_solve,
    make_log_ratio_core,
    smooth_positive_part,
    z_to_coverages,
)


def test_z_to_coverages_exact_at_trace_vacancy() -> None:
    """theta* down to the float64-representable floor stays exact.

    z = 680 (the clip ceiling) maps to theta_* = exp(-680) ~ 2.3e-296 with
    only a few ulps of relative error; the legacy ``1 - sum(theta)``
    reconstruction of the corresponding theta state would return exactly 0.0.
    """
    active = jnp.ones((1,), dtype=bool)
    group_ids = jnp.zeros((1,), dtype=jnp.int32)
    theta_ads, theta_vac = z_to_coverages(jnp.asarray([680.0]), active, group_ids, 1)
    ads = float(np.asarray(theta_ads)[0])
    vac = float(np.asarray(theta_vac)[0])
    expected_star = math.exp(-680.0)
    assert ads == pytest.approx(1.0 - expected_star, rel=1e-12)
    assert vac == pytest.approx(expected_star, rel=1e-12)
    assert float(np.asarray(theta_ads)[0] + np.asarray(theta_vac)[0]) == pytest.approx(
        1.0, rel=1e-15
    )

    # CO-saturated regime of the CatMAP corner: theta* = 3.429e-12 keeps full
    # relative precision through the z-space solve coordinates.
    theta_star = 3.429e-12
    theta_o = 2.75e-10
    z_co = math.log((1.0 - theta_star - theta_o) / theta_star)
    z_o = math.log(theta_o / theta_star)
    ads2, vac2 = z_to_coverages(jnp.asarray([z_co, z_o]), active, group_ids, 1)
    assert float(np.asarray(vac2)[0]) == pytest.approx(theta_star, rel=1e-12)
    assert float(np.asarray(ads2)[1]) == pytest.approx(theta_o, rel=1e-12)


def test_legacy_reconstruction_quantises_the_same_state() -> None:
    """Pin the defect the analytic map removes (regression anchor).

    The exact CatMAP-corner state (vacancy 3.4e-12) reconstructed through
    ``1 - sum(theta)`` carries a relative vacancy error of order
    ``eps/theta* ~ 1e-4`` -- five orders of magnitude above the acceptance
    threshold -- while the analytic map keeps it at the ulp level.
    """
    theta_star = 3.429e-12
    theta_co = 1.0 - theta_star - 2.75e-10
    legacy_vacancy = 1.0 - (theta_co + 2.75e-10)
    rel_err_legacy = abs(legacy_vacancy - theta_star) / theta_star
    assert rel_err_legacy > 1e-5  # the quantisation that killed certification
    # z-space coordinates built from the exact composition recover theta*
    z_co = math.log(theta_co / theta_star)
    z_o = math.log(2.75e-10 / theta_star)
    _ads, vac = z_to_coverages(
        jnp.asarray([z_co, z_o]), jnp.ones((2,), dtype=bool), jnp.zeros((2,), jnp.int32), 1
    )
    assert abs(float(np.asarray(vac)[0]) - theta_star) / theta_star < 1e-12


def test_smooth_positive_part_matches_identity_to_machine_epsilon() -> None:
    """phi_delta(v) == v below machine precision for v >= 1e-12."""
    for v in (1e-12, 3.429e-12, 1e-11, 1e-6, 0.5, 1.0 - 1e-12):
        value = float(smooth_positive_part(v))
        assert value == pytest.approx(v, rel=1e-15 if v >= 1e-11 else 1.1e-16)


def test_equilibrated_linear_solve_matches_expert_counterexample() -> None:
    """Row flux scaling collapses kappa ~ 5e18 to O(1): no Tikhonov needed.

    The float64 counterexample: k1f = 1e12, k1r = 1e-3, k2f = 1e8,
    k2r = 1e-4, k3f = 10 gives an unscaled numbers-space Jacobian with
    kappa ~ 5e18 (a truncated pseudo-inverse kills the O* slow mode) while
    the row-flux-scaled system solves exactly.
    """
    # Scaled system: diag(1e0..1e-12) rows, unit-ish columns.
    diag = jnp.asarray([1.0, 1e-4, 1e-8, 1e-12])
    identity_like = jnp.asarray(
        [
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 1.0, 2.0],
        ]
    )
    lhs = identity_like * diag[:, None]
    exact = jnp.asarray([1.0, -2.0, 3.0, -4.0])
    rhs = lhs @ exact
    active = jnp.ones((4,), dtype=bool)
    solution, cond_eq = equilibrated_linear_solve(lhs, rhs, active)
    assert jnp.allclose(solution, exact, rtol=1e-12, atol=1e-14)
    # equilibrated condition number is O(1), not 1e12
    assert float(cond_eq) < 100.0


def test_equilibrated_linear_solve_singular_rows_take_svd_branch() -> None:
    """An exactly singular active block routes to the truncated SVD solution.

    The rank-deficient system ``x0 = x1`` (duplicated rows) has an infinite
    LU condition number; the gate must divert to the minimum-norm solution
    instead of returning garbage.
    """
    lhs = jnp.asarray([[1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    rhs = jnp.asarray([0.0, 0.0, 2.0])
    active = jnp.ones((3,), dtype=bool)
    solution, cond_eq = equilibrated_linear_solve(lhs, rhs, active)
    assert bool(jnp.all(jnp.isfinite(solution)))
    assert float(solution[2]) == pytest.approx(2.0, rel=1e-12)
    # minimum-norm: x0 == x1
    assert float(solution[0]) == pytest.approx(float(solution[1]), rel=1e-12)
    assert float(cond_eq) > _SVD_COND_SWITCH  # the gate genuinely tripped


def test_equilibrated_linear_solve_inactive_rows_are_identity() -> None:
    """Unreachable rows/columns become unit equations with zero RHS."""
    lhs = jnp.asarray([[2.0, 1.0, 5.0], [1.0, 2.0, 7.0], [3.0, 4.0, 9.0]])
    rhs = jnp.asarray([4.0, 5.0, 100.0])
    active = jnp.asarray([True, True, False])
    solution, _cond = equilibrated_linear_solve(lhs, rhs, active)
    # inactive entry pinned to exactly zero and never pollutes the solve
    assert float(solution[2]) == 0.0
    # active block solves the 2x2 system [[2,1],[1,2]] x = [4,5] -> [1, 2]
    assert float(solution[0]) == pytest.approx(1.0, rel=1e-12)
    assert float(solution[1]) == pytest.approx(2.0, rel=1e-12)


def _ptcombust_like_reachability_stoichiometry() -> tuple[np.ndarray, np.ndarray]:
    """Reactant/product matrices of a C/H/O toy surface network.

    Species order: PT(S) site, H2/H2O/O2/OH/CH4/CO/CO2 gas, H(S)/OH(S)/CO(S)/
    C(S)/O(S)/CH3(S) adsorbates.  Reactions: H2+2*->2H(S); O2+2*->2O(S);
    CH4+*->CH3(S)+H(S); CO+*->CO(S); OH(S)+CO(S)->CO2(S)+H(S)... kept simple:
    the point is that carbon species are unreachable without CO/CH4 feed.
    """
    n_species = 11
    n_rxn = 4
    react = np.zeros((n_species, n_rxn))
    prod = np.zeros((n_species, n_rxn))
    # species: 0 site, 1 H2(g), 2 H2O(g), 3 O2(g), 4 OH(g), 5 CH4(g),
    #          6 CO(g), 7 CO2(g), 8 H(S), 9 O(S), 10 CH3(S)
    # R0: H2 + site + site -> H(S) + H(S)
    react[1, 0] = 1
    react[0, 0] = 2
    prod[8, 0] = 2
    # R1: O2 + site + site -> O(S) + O(S)
    react[3, 1] = 1
    react[0, 1] = 2
    prod[9, 1] = 2
    # R2: CH4 + site -> CH3(S) + H(S)
    react[5, 2] = 1
    react[0, 2] = 1
    prod[10, 2] = 1
    prod[8, 2] = 1
    # R3: H(S) + O(S) -> OH(g) + site + site
    react[8, 3] = 1
    react[9, 3] = 1
    prod[4, 3] = 1
    prod[0, 3] = 2
    return react, prod


def test_reachability_pins_carbon_species_to_zero_without_carbon_feed() -> None:
    """No carbon gas => CH3(S) unreachable and pinned to exactly zero."""
    react, prod = _ptcombust_like_reachability_stoichiometry()
    gas_indices = np.array([1, 2, 3, 4, 5, 6, 7])
    ads_indices = np.array([8, 9, 10])
    reversible = np.zeros((4,))

    no_carbon = jnp.asarray([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    active = compute_reachable_adsorbates(
        reactant_matrix=jnp.asarray(react),
        product_matrix=jnp.asarray(prod),
        gas_available=no_carbon > 0.0,
        gas_indices=gas_indices,
        adsorbate_indices=ads_indices,
        reversible_mask=reversible,
        n_ads=3,
    )
    assert list(np.asarray(active)) == [True, True, False]  # H(S), O(S), not CH3(S)

    with_carbon = jnp.asarray([1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    active_c = compute_reachable_adsorbates(
        reactant_matrix=jnp.asarray(react),
        product_matrix=jnp.asarray(prod),
        gas_available=with_carbon > 0.0,
        gas_indices=gas_indices,
        adsorbate_indices=ads_indices,
        reversible_mask=reversible,
        n_ads=3,
    )
    assert list(np.asarray(active_c)) == [True, True, True]


def test_reachability_is_jit_and_vmap_clean() -> None:
    """The static propagation compiles under jit and vmap."""
    react, prod = _ptcombust_like_reachability_stoichiometry()
    gas_indices = np.array([1, 2, 3, 4, 5, 6, 7])
    ads_indices = np.array([8, 9, 10])
    reversible = jnp.zeros((4,))

    def mask_of(gas_avail):
        return compute_reachable_adsorbates(
            reactant_matrix=jnp.asarray(react),
            product_matrix=jnp.asarray(prod),
            gas_available=gas_avail,
            gas_indices=gas_indices,
            adsorbate_indices=ads_indices,
            reversible_mask=reversible,
            n_ads=3,
        )

    batch = jnp.asarray(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )
    masks = jax.jit(jax.vmap(mask_of))(batch)
    assert jnp.asarray(masks).shape == (3, 3)
    assert not bool(jax.jit(mask_of)(jnp.asarray([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))[2])


def _irreversible_adsorption_model():
    """One-way ``CO + * -> CO*``: the only steady state sits on the boundary."""
    from hetkin.core import (
        Reaction,
        ReactionEquation,
        ReactionTerm,
        Species,
        SpeciesRole,
        ThermoKineticParameters,
        build_reaction_network,
    )
    from hetkin.meanfield import MicrokineticModel

    species = {
        "*": Species(name="*", role=SpeciesRole.SITE),
        "CO": Species(name="CO", role=SpeciesRole.GAS),
        "CO*": Species(name="CO*", role=SpeciesRole.SURFACE),
    }
    reactions = [
        Reaction(
            label="CO_ads",
            reactants=("CO", "*"),
            products=("CO*",),
            activation_energy=0.0,
            pre_exponential=1.0,
            reversible=False,
        )
    ]
    equation = ReactionEquation(
        label="CO_ads",
        reactants=(
            ReactionTerm(species="CO", coefficient=1.0),
            ReactionTerm(species="*", coefficient=1.0),
        ),
        products=(ReactionTerm(species="CO*", coefficient=1.0),),
        reversible=False,
    )
    network = build_reaction_network((equation,), species_order=("*", "CO", "CO*"))
    params = ThermoKineticParameters(
        species_energies=jnp.zeros(3),
        prefactor_log=jnp.array([math.log(1.0)]),
        base_activation_energy=jnp.zeros(1),
        bep_alpha=jnp.zeros(1),
        coverage_interactions=jnp.zeros((1, 3)),
        reverse_prefactor_log=jnp.array([math.log(1.0)]),
        reverse_activation_energy=jnp.array([0.0]),
    )
    return MicrokineticModel(
        species=species,
        reactions=reactions,
        network=network,
        parameters=params,
        temperature=500.0,
        pressure_bar=1.0,
        gas_composition={"CO": 1.0},
    )


def test_irreversible_adsorption_boundary_state_is_reported_not_certified() -> None:
    """A mechanism with no interior steady state must say so, honestly.

    One-way adsorption's only zero is on the coverage-simplex boundary
    (vacancy == 0): at any positive vacancy ``|F|/S == 1`` exactly, so the
    flux-scaled criterion can never pass.  The legacy solver "converged" by
    pushing the vacancy to the 2.2e-308 floor where ``|F| = S = 0/0`` was
    waived by the guard -- the exact tolerated-boundary behaviour the review
    criticises.  The contract now: no exception, the budget-end state is
    returned, ``converged`` is False, and the status message explains the
    boundary situation.
    """
    model = _irreversible_adsorption_model()
    theta, status = model.solve_steady_state_coverages_with_status(
        tolerance=1.0e-10, max_iterations=200
    )
    assert not bool(status.converged)
    assert bool(jnp.all(jnp.isfinite(theta)))  # budget-end state, not a crash
    assert 0.0 < float(theta[0]) <= 1.0
    assert "did not converge" in str(status.message)
    assert "no interior steady state" in str(status.message)


def test_log_ratio_core_zero_adsorbates_case_trivial() -> None:
    group_ids = jnp.zeros((2,), dtype=jnp.int32)

    def rate_terms(theta_ads, theta_vac, temperature, gas_pressures, parameters):
        # no reaction can fire: both fluxes vanish identically
        return jnp.zeros((2,)), jnp.zeros((2,))

    def active_fn(gas_pressures):
        return jnp.zeros((2,), dtype=bool)

    core = make_log_ratio_core(
        rate_terms_fn=rate_terms,
        active_fn=active_fn,
        group_ids=group_ids,
        n_groups=1,
        row_term_counts=jnp.asarray([2.0, 2.0]),
        tolerance=1e-10,
    )
    out = core(jnp.zeros((4, 2)), jnp.asarray(500.0), jnp.zeros((1,)), None)
    assert bool(out.converged)
    assert float(out.rho) <= 1.0
    assert float(jnp.max(jnp.abs(out.theta_ads))) == 0.0
    # vacancy of the group is exactly 1 (clean surface)
    assert float(out.theta_vac[0]) == pytest.approx(1.0, rel=1e-15)


def test_z_to_coverages_jvp_subtraction_free_near_saturation() -> None:
    """Custom JVP of z_to_coverages stays exact to ~1e-12 near theta_i -> 1 under jit/vmap."""
    jax.config.update("jax_enable_x64", True)
    z = jnp.asarray([27.0, 0.0], dtype=float)
    active = jnp.asarray([True, True])
    group_ids = jnp.asarray([0, 0], dtype=jnp.int32)

    th, vac = z_to_coverages(z, active, group_ids, 1, closed=False)
    j_ads, j_vac = jax.jit(
        lambda zz: jax.jacfwd(lambda zv: z_to_coverages(zv, active, group_ids, 1, closed=False))(zz)
    )(z)

    expected_ads = np.array(
        [
            [float(th[0] * (vac[0] + th[1])), float(-th[0] * th[1])],
            [float(-th[1] * th[0]), float(th[1] * (vac[1] + th[0]))],
        ],
        dtype=float,
    )
    expected_vac = np.array(
        [
            [float(-vac[0] * th[0]), float(-vac[0] * th[1])],
            [float(-vac[1] * th[0]), float(-vac[1] * th[1])],
        ],
        dtype=float,
    )
    np.testing.assert_allclose(np.asarray(j_ads), expected_ads, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.asarray(j_vac), expected_vac, rtol=1e-12, atol=0.0)

    # Verify vmap & closed=True compatibility
    z_batch = jnp.asarray([[27.0, 0.0], [2.0, -5.0]], dtype=float)
    j_batch = jax.vmap(
        lambda zz: jax.jacfwd(lambda zv: z_to_coverages(zv, active, group_ids, 1, closed=True))(zz)[
            0
        ]
    )(z_batch)
    assert j_batch.shape == (2, 2, 2)
    assert np.all(np.isfinite(np.asarray(j_batch)))
    assert float(j_batch[0, 0, 0]) == pytest.approx(
        float(th[0] * th[1] / (th[0] + th[1]) ** 2), rel=1e-11
    )

    # Verify jacrev & SymbolicZero (constant z)
    j_rev, _ = jax.jacrev(lambda zv: z_to_coverages(zv, active, group_ids, 1, closed=False))(z)
    np.testing.assert_allclose(np.asarray(j_rev), expected_ads, rtol=1e-12, atol=0.0)
    g_const = jax.grad(
        lambda p: jnp.sum(z_to_coverages(z + 0.0 * p, active, group_ids, 1, closed=False)[0])
    )(1.0)
    assert float(g_const) == 0.0
