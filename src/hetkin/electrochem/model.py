#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Electrochemical extensions to the mean-field model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import dataclasses
from dataclasses import dataclass
from typing import Any, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core.electrochem_kinetics import (
    KINETICS_MODEL_BUTLER_VOLMER,
    KINETICS_MODEL_MARCUS,
    double_layer_stark_shift,
    electrochem_free_energy_shift_ev,
    kinetics_model_code,
    marcus_activation_energy_ev,
    marcus_hush_chidsey_barrier_ev,
)
from hetkin.core.mechanism import Reaction
from hetkin.core.thermo import reaction_free_energies
from hetkin.core.types import ThermoKineticParameters
from hetkin.core.units import ELEMENTARY_CHARGE_C as _ELEMENTARY_CHARGE_C, K_B_EV, LN_10
from hetkin.electrochem.barriers import BARRIER_SMOOTH_TAU_EV, smooth_max2, smooth_max3
from hetkin.electrochem.current import (
    faradaic_efficiencies as _compute_faradaic_efficiencies,
)
from hetkin.electrochem.ir_drop import solve_ir_drop
from hetkin.meanfield import MicrokineticModel
from hetkin.meanfield.model import TemperatureLike
from hetkin.schema import DoubleLayerCorrection


class ComputationalHydrogenElectrode:
    """CHE helper for proton-electron free-energy shifts."""

    def proton_electron_free_energy_shift(
        self,
        *,
        n_electrons: int,
        potential: float,
        pH: float,
        temperature: float,
    ) -> float:
        ph_term = LN_10 * K_B_EV * temperature * pH
        return -float(n_electrons) * (potential + ph_term)

    def virtual_species_energy(
        self,
        name: str,
        *,
        potential: float,
        pH: float,
        temperature: float,
        g_h2: float = 0.0,
        g_h2o: float = -2.46,
    ) -> float:
        """Free energy (eV) of a virtual electrochemical species under CHE.

        Parameters
        ----------
        name:
            Virtual species token: ``"H(e)"``, ``"H_e"``, ``"pe_g"``,
            ``"ele_g"``, ``"OH(e)"``, or ``"OH_e"``.
        potential:
            Electrode potential in V vs. SHE.
        pH:
            Solution pH (shifts the H+/H2 equilibrium by kT*ln(10)*pH per electron).
        temperature:
            Temperature in K.
        g_h2:
            Reference free energy of H₂ gas in eV (default 0 at CHE reference).
        g_h2o:
            Reference free energy of liquid H₂O in eV (default −2.46 eV,
            corresponding to the experimental ΔGf°(H₂O, liq) = −2.458 eV).

        Returns
        -------
        Free energy in eV.
        """
        ph_term = LN_10 * K_B_EV * float(temperature) * float(pH)
        u = float(potential)
        norm = name.strip()
        if norm in {"H(e)", "H_e", "pe_g", "ele_g"}:
            # G(H+ + e-) = 0.5*G(H2) - eU - kT*ln10*pH
            return 0.5 * g_h2 - u - ph_term
        if norm in {"OH(e)", "OH_e"}:
            # G(OH-) = G(H2O) - G(H+ + e-)
            g_he = 0.5 * g_h2 - u - ph_term
            return g_h2o - g_he
        raise ValueError(f"Unknown virtual electrochemical species: {name!r}")


@dataclass(frozen=True, slots=True)
class PolarizationResult:
    """Outcome of a potential sweep for an electrochemical microkinetic model."""

    potentials: jax.Array
    current_densities: jax.Array
    rates_per_step: dict[str, jax.Array]
    coverages: dict[str, jax.Array]
    temperature: float
    pH: float
    applied_potentials: jax.Array | None = None
    interfacial_potentials: jax.Array | None = None
    partial_currents: dict[str, jax.Array] | None = None
    faradaic_efficiencies: dict[str, jax.Array] | None = None
    reaction_orders: dict[str, jax.Array] | None = None
    ph_reaction_order: jax.Array | None = None
    drc: dict[str, jax.Array] | None = None


@dataclass(frozen=True, slots=True)
class TafelFitResult:
    """Linear fit of overpotential vs. log10|j|."""

    tafel_slope_mV_per_dec: float
    exchange_current_density: float
    eta_window: tuple[float, float]
    r_squared: float


#: CatMAP ThermodynamicScaler virtual proton-electron pair tokens whose free
#: energy is lowered by ``-U`` per electron under the CHE-style convention.
_CATMAP_PROTON_ELECTRON_TOKENS = frozenset({"pe_g", "ele_g"})


class ElectrochemicalMicrokineticModel(MicrokineticModel):
    """Mean-field model with simple CHE/Butler-Volmer style barrier shifts."""

    def __init__(
        self,
        *,
        potential: float,
        pH: float,
        double_layer_by_species: Mapping[str, DoubleLayerCorrection] | None = None,
        **kwargs: Any,
    ) -> None:
        self.potential = potential
        self.pH = pH
        self.che = ComputationalHydrogenElectrode()
        self.double_layer_by_species = (
            {}
            if double_layer_by_species is None
            else {str(name): correction for name, correction in double_layer_by_species.items()}
        )
        super().__init__(**kwargs)
        self._runtime_parameter_seed = self.parameters
        if self._explicit_parameters and self.reactions:
            self.parameters = self._rebuild_explicit_parameters(
                parameter_seed=self._runtime_parameter_seed
            )

    def _electrons_transferred_for(self, reaction: Reaction) -> int:
        if reaction.electrons_transferred or reaction.protons_transferred is not None:
            return int(reaction.electrons_transferred)
        return self._proton_electron_count(reaction)

    def _effective_protons_for(self, reaction: Reaction) -> int:
        if reaction.protons_transferred is not None:
            return int(reaction.protons_transferred)
        return self._electrons_transferred_for(reaction)

    def _proton_electron_count(self, reaction: Reaction) -> int:
        """Net proton-electron pairs consumed by a reaction.

        CatMAP's ``ThermodynamicScaler`` assigns free energy ``-eU`` per
        ``pe_g`` / ``ele_g`` virtual species: positive count when consumed
        (reduction direction, reactant side) and negative count when produced
        (oxidation direction, product side).
        """
        if not (reaction.electrons_transferred or 0):
            consumed = 0
            produced = 0
            for token in _CATMAP_PROTON_ELECTRON_TOKENS:
                consumed += sum(1 for name in reaction.reactants if name == token)
                produced += sum(1 for name in reaction.products if name == token)
            net = consumed - produced
            if net:
                return net
        return int(reaction.electrons_transferred or 0)

    def _effective_rhe_potential(self) -> float:
        """Convert applied SHE potential + solution pH to effective CHE potential (V)."""
        return -self.che.proton_electron_free_energy_shift(
            n_electrons=1,
            potential=float(self.potential),
            pH=float(self.pH),
            temperature=float(self.temperature),
        )

    def _reaction_electrochem_shift(
        self,
        reaction: Reaction,
        *,
        potential: Any,
        pH: Any,
        temperature: Any,
    ) -> Any:
        n_e = self._electrons_transferred_for(reaction)
        n_h = self._effective_protons_for(reaction)
        if n_e == 0 and n_h == 0:
            return 0.0
        return electrochem_free_energy_shift_ev(
            electrons_transferred=n_e,
            protons_transferred=n_h,
            potential_v=potential,
            ph=pH,
            temperature_k=temperature,
        )

    def _reaction_ts_stark_shift(self, reaction: Reaction, potential: Any) -> Any:
        if (
            reaction.transition_state_dipole_debye == 0.0
            and reaction.transition_state_polarizability_debye_per_v == 0.0
        ):
            return 0.0
        return double_layer_stark_shift(
            potential,
            dipole_debye=reaction.transition_state_dipole_debye,
            polarizability_debye_per_v=reaction.transition_state_polarizability_debye_per_v,
            pzc_v=reaction.pzc_v,
            double_layer_thickness_angstrom=reaction.double_layer_thickness_angstrom,
        )

    def _dl_species_shifts_array(self, potentials: jax.Array) -> jax.Array:
        n_pot = int(potentials.shape[0])
        if not self.double_layer_by_species:
            return jnp.zeros((n_pot, self.network.n_species), dtype=float)
        dl_shifts = jnp.zeros((n_pot, self.network.n_species), dtype=float)
        for idx, species_name in enumerate(self.network.species_names):
            correction = self.double_layer_by_species.get(species_name)
            if correction is None:
                continue
            shift = jnp.asarray(correction.correction_ev(cast(Any, potentials)), dtype=float)
            dl_shifts = dl_shifts.at[:, idx].set(shift)
        return dl_shifts

    def _reaction_electrochem_table(self) -> tuple[Any, ...]:
        cached = cast(tuple[Any, ...] | None, getattr(self, "_ec_rxn_meta_cache", None))
        if cached is not None:
            return cached
        base_ea_fn = super().effective_activation_energy
        ea_f_zero = np.asarray([float(base_ea_fn(rxn)) for rxn in self.reactions], dtype=float)
        ea_r_zero = np.asarray(
            [
                (
                    float(base_ea_fn(rxn))
                    if rxn.reverse_activation_energy is None
                    else float(rxn.reverse_activation_energy)
                )
                for rxn in self.reactions
            ],
            dtype=float,
        )
        n_e = np.asarray(
            [self._electrons_transferred_for(rxn) for rxn in self.reactions], dtype=float
        )
        n_h = np.asarray([self._effective_protons_for(rxn) for rxn in self.reactions], dtype=float)
        beta = np.asarray([float(rxn.symmetry_factor) for rxn in self.reactions], dtype=float)
        is_ec = (n_e != 0.0) | (n_h != 0.0)
        if getattr(self, "_explicit_parameters", False):
            has_rev = np.asarray(
                [
                    bool(rxn.reversible and rxn.reverse_activation_energy is not None)
                    for rxn in self.reactions
                ],
                dtype=bool,
            )
        else:
            has_rev = np.asarray([bool(rxn.reversible) for rxn in self.reactions], dtype=bool)
        modes = np.asarray(
            [kinetics_model_code(rxn.kinetics_model) for rxn in self.reactions],
            dtype=np.int32,
        )
        lam = np.asarray(
            [
                (
                    np.nan
                    if rxn.reorganization_energy_ev is None
                    else float(rxn.reorganization_energy_ev)
                )
                for rxn in self.reactions
            ],
            dtype=float,
        )
        ts_mu = np.asarray(
            [float(rxn.transition_state_dipole_debye) for rxn in self.reactions],
            dtype=float,
        )
        ts_alpha = np.asarray(
            [float(rxn.transition_state_polarizability_debye_per_v) for rxn in self.reactions],
            dtype=float,
        )
        ts_pzc = np.asarray([float(rxn.pzc_v) for rxn in self.reactions], dtype=float)
        ts_d = np.asarray(
            [float(rxn.double_layer_thickness_angstrom) for rxn in self.reactions],
            dtype=float,
        )
        non_catmap_mask = np.asarray(
            [0.0 if self._uses_catmap_semantics(rxn) else 1.0 for rxn in self.reactions],
            dtype=float,
        )
        table = (
            ea_f_zero,
            ea_r_zero,
            n_e,
            n_h,
            beta,
            is_ec,
            has_rev,
            modes,
            lam,
            ts_mu,
            ts_alpha,
            ts_pzc,
            ts_d,
            non_catmap_mask,
        )
        self._ec_rxn_meta_cache = table
        return table

    def _potential_adjusted_barriers(self, reaction: Reaction) -> tuple[float, float]:
        """Return detailed-balance-consistent ``(Ea_f, Ea_r)`` at current ``(U, pH)``."""
        ea_f_zero = float(super().effective_activation_energy(reaction))
        mode = kinetics_model_code(reaction.kinetics_model)
        shift = float(
            self._reaction_electrochem_shift(
                reaction,
                potential=float(self.potential),
                pH=float(self.pH),
                temperature=float(self.temperature),
            )
        )
        ts_shift = float(self._reaction_ts_stark_shift(reaction, float(self.potential)))
        if mode != KINETICS_MODEL_BUTLER_VOLMER:
            lam = float(reaction.reorganization_energy_ev or 1.0)
            if getattr(self, "_explicit_parameters", False):
                seed = super()._effective_parameters(
                    self._runtime_parameter_seed, float(self.temperature)
                )
                rxn_idx = self.reactions.index(reaction)
                species_e = seed.species_energies
                if self.double_layer_by_species:
                    species_e = (
                        species_e
                        + self._dl_species_shifts_array(
                            jnp.asarray([float(self.potential)], dtype=float)
                        )[0]
                    )
                dg_0 = float(reaction_free_energies(self.network, species_e)[rxn_idx])
            else:
                ea_r_0 = (
                    ea_f_zero
                    if reaction.reverse_activation_energy is None
                    else float(reaction.reverse_activation_energy)
                )
                dl_0 = 0.0
                if self.double_layer_by_species:
                    species_e = self._dl_species_shifts_array(
                        jnp.asarray([float(self.potential)], dtype=float)
                    )[0]
                    dl_0 = float(
                        reaction_free_energies(self.network, species_e)[
                            self.reactions.index(reaction)
                        ]
                    )
                dg_0 = (ea_f_zero - ea_r_0) + dl_0
            delta_g = dg_0 + shift
            if mode == KINETICS_MODEL_MARCUS:
                ea_f = float(marcus_activation_energy_ev(delta_g, lam)) + ts_shift
                ea_r = (
                    float(marcus_activation_energy_ev(-delta_g, lam)) + ts_shift
                    if reaction.reversible
                    else float("nan")
                )
            else:
                ea_f = (
                    float(marcus_hush_chidsey_barrier_ev(delta_g, lam, float(self.temperature)))
                    + ts_shift
                )
                ea_r = (
                    float(marcus_hush_chidsey_barrier_ev(-delta_g, lam, float(self.temperature)))
                    + ts_shift
                    if reaction.reversible
                    else float("nan")
                )
            return ea_f, ea_r

        is_ec = (self._electrons_transferred_for(reaction) != 0) or (
            self._effective_protons_for(reaction) != 0
        )
        dl_is = 0.0
        dg_dl = 0.0
        if self.double_layer_by_species:
            dl_vec = self._dl_species_shifts_array(
                jnp.asarray([float(self.potential)], dtype=float)
            )[0]
            rxn_idx = self.reactions.index(reaction)
            dl_is = float(dl_vec @ self.network.reactant_matrix[:, rxn_idx])
            dl_fs = float(dl_vec @ self.network.product_matrix[:, rxn_idx])
            dg_dl = dl_fs - dl_is
        raw_ea_f = (
            ea_f_zero + float(reaction.symmetry_factor) * shift + ts_shift - dl_is
            if is_ec
            else ea_f_zero + ts_shift - dl_is
        )
        if reaction.reverse_activation_energy is None:
            if getattr(self, "_explicit_parameters", False):
                return max(raw_ea_f, 0.0), float("nan")
            ea_r_zero = ea_f_zero
        else:
            ea_r_zero = float(reaction.reverse_activation_energy)
        if not is_ec:
            delta_g = (ea_f_zero - ea_r_zero) + dg_dl
            ea_f_eff = max(raw_ea_f, delta_g, 0.0)
            ea_r_eff = max(ea_f_eff - delta_g, 0.0)
            return ea_f_eff, ea_r_eff
        delta_g = (ea_f_zero - ea_r_zero) + shift + dg_dl
        ea_f_eff = max(raw_ea_f, delta_g, 0.0)
        ea_r_eff = max(ea_f_eff - delta_g, 0.0)
        return ea_f_eff, ea_r_eff

    def effective_activation_energy(self, reaction: Reaction) -> float:
        ea_f_eff, _ = self._potential_adjusted_barriers(reaction)
        return ea_f_eff

    def effective_reverse_activation_energy(self, reaction: Reaction) -> float:
        """Reverse barrier with Butler–Volmer shifts and a thermo-consistent clamp.

        Ensures ``Ea_f >= 0``, ``Ea_r >= 0``, and ``Ea_f - Ea_r == DG(U, pH)``
        so detailed balance ``k_f / k_r = K_eq(U, pH)`` holds across all
        potentials, including clamped endergonic or exergonic limits.
        """
        _, ea_r_eff = self._potential_adjusted_barriers(reaction)
        return ea_r_eff

    def _uses_catmap_semantics(self, reaction: Reaction) -> bool:
        if reaction.electrons_transferred:
            return False
        return any(
            token in reaction.reactants or token in reaction.products
            for token in _CATMAP_PROTON_ELECTRON_TOKENS
        )

    # ------------------------------------------------------------------
    # Electrochemical observables
    # ------------------------------------------------------------------

    def _coerce_n_electrons_vector(
        self,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
    ) -> jax.Array:
        labels = list(self.network.reaction_labels)
        if isinstance(n_electrons, Mapping):
            values = [int(n_electrons.get(label, 0)) for label in labels]
            return jnp.asarray(values, dtype=float)
        array = jnp.asarray(n_electrons, dtype=float)
        if array.shape != (len(labels),):
            raise ValueError(f"n_electrons must have length {len(labels)} (one per reaction)")
        return array

    def current_density(
        self,
        *,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
        site_density_per_cm2: float,
        rates_by_step: jax.Array | None = None,
        coverages: jax.Array | None = None,
        temperature: float | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        initial_guess: jax.Array | None = None,
    ) -> float:
        """Faradaic current density ``j = -e * Gamma * Σ_i n_i * r_i`` (A/cm²).

        Sign convention: cathodic (electrons consumed by the surface, n_e > 0)
        gives a negative j.  ``rates_by_step`` may be supplied to skip the
        steady-state solve; otherwise the sweep solves internally.
        """

        n_vector = self._coerce_n_electrons_vector(n_electrons)
        if rates_by_step is None:
            if coverages is None:
                coverages = self.solve_steady_state_coverages(
                    initial_guess=initial_guess,
                    temperature=temperature,
                    gas_partial_pressures=gas_partial_pressures,
                )
            rates_by_step = self.net_rates_array(
                coverages,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
            )
        rates_by_step = jnp.asarray(rates_by_step, dtype=float)
        scalar = jnp.sum(n_vector * rates_by_step) * float(site_density_per_cm2)
        return float(-_ELEMENTARY_CHARGE_C * scalar)

    def _effective_parameters(
        self,
        parameters: ThermoKineticParameters,
        temperature: float | jax.Array,
    ) -> ThermoKineticParameters:
        effective = super()._effective_parameters(parameters, temperature)
        if not self.double_layer_by_species:
            return effective
        corrections = jnp.zeros_like(effective.species_energies)
        for index, species_name in enumerate(self.network.species_names):
            correction = self.double_layer_by_species.get(species_name)
            if correction is None:
                continue
            corrections = corrections.at[index].set(correction.correction_ev(self.potential))
        return dataclasses.replace(
            effective,
            species_energies=effective.species_energies + corrections,
        )

    def _sweep_clone(self, potential: float) -> ElectrochemicalMicrokineticModel:
        """Shallow clone with ``self.potential`` swapped; rebuilds barrier params from reactions."""

        clone = copy.copy(self)
        clone.potential = float(potential)
        if self.reactions:
            if getattr(self, "_explicit_parameters", False):
                clone.parameters = clone._rebuild_explicit_parameters(
                    parameter_seed=self._runtime_parameter_seed,
                )
            else:
                clone.parameters = clone._build_legacy_parameters()
        return clone

    def _rebuild_explicit_parameters(
        self,
        *,
        parameter_seed: ThermoKineticParameters | None = None,
    ) -> ThermoKineticParameters:
        """Rebuild potential-consistent kinetic arrays while preserving compiled thermo fields."""

        seed = self.parameters if parameter_seed is None else parameter_seed
        batched = self._electrochem_parameters_grid(
            jnp.asarray([float(self.potential)], dtype=float),
            temperature=self.temperature,
            pH=self.pH,
            seed_override=seed,
            include_double_layer=False,
        )
        return cast(
            ThermoKineticParameters,
            jax.tree.map(
                lambda leaf: (
                    leaf[0]
                    if isinstance(leaf, jax.Array) and leaf.ndim >= 1 and leaf.shape[0] == 1
                    else leaf
                ),
                batched,
            ),
        )

    def _build_legacy_parameters(self) -> ThermoKineticParameters:
        """Build legacy kinetic parameters including Non-PCET, Stark TS, and Marcus/MHC."""
        base = super()._build_legacy_parameters()
        if not self.reactions:
            return base
        batched = self._electrochem_parameters_grid(
            jnp.asarray([float(self.potential)], dtype=float),
            temperature=self.temperature,
            pH=self.pH,
            seed_override=base,
            include_double_layer=False,
        )
        return cast(
            ThermoKineticParameters,
            jax.tree.map(
                lambda leaf: (
                    leaf[0]
                    if isinstance(leaf, jax.Array) and leaf.ndim >= 1 and leaf.shape[0] == 1
                    else leaf
                ),
                batched,
            ),
        )

    def build_runtime_parameters(
        self,
        *,
        parameters: ThermoKineticParameters | None = None,
        temperature: TemperatureLike | None = None,
        potential: float | None = None,
        pH: float | None = None,
    ) -> ThermoKineticParameters:
        runtime_model = self if potential is None else self._sweep_clone(float(potential))
        if pH is not None:
            runtime_model.pH = float(pH)
        runtime_temperature = (
            runtime_model.temperature if temperature is None else float(temperature)
        )
        runtime_parameters = runtime_model._runtime_parameters(parameters)
        return runtime_model._effective_parameters(runtime_parameters, runtime_temperature)

    def unshifted_base_parameters(self) -> ThermoKineticParameters:
        """Return zero-potential seed parameters before potential/pH shifts."""
        if getattr(self, "_explicit_parameters", False) or not self.reactions:
            return self._runtime_parameter_seed
        return super()._build_legacy_parameters()

    def parameters_at_potential_ph(
        self,
        *,
        potential: float | jax.Array,
        pH: float | jax.Array,
        temperature: float | jax.Array | None = None,
        base_parameters: ThermoKineticParameters | None = None,
    ) -> ThermoKineticParameters:
        """Return traced ``ThermoKineticParameters`` at scalar ``(potential, pH)``.

        Shares the exact CHE proton--electron scaling used by
        :meth:`_batch_potential_parameters`, accepting live traced JAX scalars
        such as dynamic interfacial pH or traced temperature during coupled solves.
        When ``base_parameters`` is supplied, its activation energies are used as
        the zero-potential reference and the potential/pH shifts are applied on
        top of them (so perturbed barriers still see the electrochemical shifts).
        """
        resolved_t = self.temperature if temperature is None else temperature
        t_scalar = jnp.asarray(resolved_t, dtype=float)
        u_scalar = jnp.asarray(potential, dtype=float)
        ph_scalar = jnp.asarray(pH, dtype=float)
        batched = self._batch_potential_parameters(
            u_scalar.reshape((1,)),
            temperature=t_scalar,
            pH=ph_scalar,
            base_parameters=base_parameters,
        )
        return cast(
            ThermoKineticParameters,
            jax.tree.map(
                lambda leaf: (
                    leaf[0]
                    if isinstance(leaf, jax.Array) and leaf.ndim >= 1 and leaf.shape[0] == 1
                    else leaf
                ),
                batched,
            ),
        )

    def _batch_potential_parameters(
        self,
        potentials: jax.Array,
        *,
        temperature: float | jax.Array,
        pH: float | jax.Array,
        base_parameters: ThermoKineticParameters | None = None,
    ) -> ThermoKineticParameters:
        """Build stacked ``ThermoKineticParameters`` across a 1D vector of potentials."""
        return self._electrochem_parameters_grid(
            potentials,
            temperature=temperature,
            pH=pH,
            base_parameters=base_parameters,
            include_double_layer=True,
        )

    def _electrochem_parameters_grid(
        self,
        potentials: jax.Array,
        *,
        temperature: float | jax.Array,
        pH: float | jax.Array,
        base_parameters: ThermoKineticParameters | None = None,
        seed_override: ThermoKineticParameters | None = None,
        include_double_layer: bool = True,
    ) -> ThermoKineticParameters:
        pot_arr = jnp.asarray(potentials, dtype=float)
        n_pot = int(pot_arr.shape[0])
        if seed_override is not None:
            seed = seed_override
        elif base_parameters is not None:
            seed = base_parameters
        elif getattr(self, "_explicit_parameters", False) or not self.reactions:
            seed = self._runtime_parameter_seed
        else:
            seed = super()._build_legacy_parameters()

        t_scalar = jnp.asarray(temperature, dtype=float)
        seed = super()._effective_parameters(seed, t_scalar)

        dl_shifts: jax.Array | None = (
            self._dl_species_shifts_array(pot_arr) if self.double_layer_by_species else None
        )
        if include_double_layer and dl_shifts is not None:
            batched_species_energies = seed.species_energies[None, :] + dl_shifts
        else:
            batched_species_energies = jnp.broadcast_to(
                seed.species_energies[None, :], (n_pot,) + seed.species_energies.shape
            )

        extra_fields: dict[str, Any] = {}
        if self.reactions:
            (
                ea_f_np,
                ea_r_np,
                n_e_np,
                n_h_np,
                beta_np,
                is_ec_np,
                has_rev_np,
                modes_np,
                lam_np,
                ts_mu_np,
                ts_alpha_np,
                ts_pzc_np,
                ts_d_np,
                non_catmap_np,
            ) = self._reaction_electrochem_table()
            ph_arr = jnp.asarray(pH, dtype=float)
            ea_f_zero = jnp.asarray(ea_f_np, dtype=float)
            ea_r_zero = jnp.asarray(ea_r_np, dtype=float)
            if base_parameters is not None:
                # Caller-supplied barriers are the zero-potential reference: apply the
                # same potential/pH shifts on top of them (the table barriers would
                # silently discard the caller's perturbed activation energies).
                ea_f_zero = jnp.asarray(seed.base_activation_energy, dtype=float)
                rev_seed = (
                    seed.base_activation_energy
                    if seed.reverse_activation_energy is None
                    else seed.reverse_activation_energy
                )
                rev_seed = jnp.asarray(rev_seed, dtype=float)
                ea_r_zero = jnp.where(jnp.isfinite(rev_seed), rev_seed, ea_f_zero)
            n_e = jnp.asarray(n_e_np, dtype=float)
            n_h = jnp.asarray(n_h_np, dtype=float)
            beta = jnp.asarray(beta_np, dtype=float)
            is_ec = jnp.asarray(is_ec_np, dtype=bool)
            has_rev = jnp.asarray(has_rev_np, dtype=bool)
            modes = jnp.asarray(modes_np, dtype=jnp.int32)
            non_catmap_mask = jnp.asarray(non_catmap_np, dtype=float)

            thermal_ph = LN_10 * K_B_EV * t_scalar * ph_arr
            dg_ec = pot_arr[:, None] * n_e[None, :] + thermal_ph * n_h[None, :]
            if dl_shifts is not None:
                dl_is = dl_shifts @ self.network.reactant_matrix
                dl_fs = dl_shifts @ self.network.product_matrix
                dg_dl = dl_fs - dl_is
            else:
                dl_is = jnp.zeros_like(dg_ec)
                dg_dl = jnp.zeros_like(dg_ec)
            delta_g_bv = (ea_f_zero[None, :] - ea_r_zero[None, :]) + dg_ec + dg_dl
            raw_ea_f = jnp.where(
                is_ec[None, :],
                ea_f_zero[None, :] + dg_ec * beta[None, :] - dl_is,
                ea_f_zero[None, :] - dl_is,
            )
            # Smooth thermodynamic envelope (tau = BARRIER_SMOOTH_TAU_EV, the SAME
            # scale as the elementary-step side ``smooth_thermo`` floor).  Replaces
            # the hard ``max(Ea, dG, 0)`` / ``max(Ea, 0)`` clamps whose C0 kinks
            # break IFT/AD gradients at barrier crossings (peer-review finding).
            # For finite inputs smooth_max3 >= max(Ea, dG, 0) >= dG, so the reverse
            # barrier Ea_f - dG is mathematically nonnegative.  The reverse barrier
            # is evaluated on the shifted logsumexp axis -- algebraically the exact
            # identity tau*logsumexp(Ea/tau, dG/tau, 0) - dG
            # = tau*logsumexp((Ea-dG)/tau, 0, -dG/tau) -- which subtracts nothing
            # and therefore cannot produce the -1-ulp cancellation a literal
            # ``bv_fwd - dG`` would at deep-anodic dG; forward/reverse still differ
            # by delta_g_bv to <= a few ulp, keeping
            # k_f / k_r = exp(-delta_g_bv / k_B T) well below 1e-12 relative.
            bv_fwd = jnp.where(
                has_rev[None, :],
                smooth_max3(raw_ea_f, delta_g_bv, jnp.zeros_like(delta_g_bv)),
                smooth_max2(raw_ea_f, jnp.zeros_like(raw_ea_f)),
            )
            _tau_envelope = BARRIER_SMOOTH_TAU_EV
            bv_rev = jnp.where(
                has_rev[None, :],
                _tau_envelope
                * jnp.logaddexp(
                    (raw_ea_f - delta_g_bv) / _tau_envelope,
                    jnp.logaddexp(jnp.zeros_like(delta_g_bv), -delta_g_bv / _tau_envelope),
                ),
                jnp.nan,
            )
            is_bv = (modes == KINETICS_MODEL_BUTLER_VOLMER)[None, :]
            batched_fwd = jnp.where(is_bv, bv_fwd, ea_f_zero[None, :])
            batched_rev = jnp.where(
                is_bv,
                bv_rev,
                jnp.where(has_rev[None, :], ea_r_zero[None, :], jnp.nan),
            )
            batched_elec_shift = dg_ec * non_catmap_mask[None, :]

            if bool(np.any(modes_np != KINETICS_MODEL_BUTLER_VOLMER)):
                extra_fields["electrochem_kinetics_mode"] = jnp.broadcast_to(
                    modes[None, :], (n_pot,) + modes.shape
                )
                lam_jax = jnp.asarray(lam_np, dtype=float)
                extra_fields["reorganization_energy_ev"] = jnp.broadcast_to(
                    lam_jax[None, :], (n_pot,) + lam_jax.shape
                )
                if not getattr(self, "_explicit_parameters", False):
                    dg0_off = jnp.where(
                        (modes != KINETICS_MODEL_BUTLER_VOLMER) & has_rev,
                        ea_f_zero - ea_r_zero,
                        0.0,
                    )
                    extra_fields["reaction_free_energy_offset_ev"] = jnp.broadcast_to(
                        dg0_off[None, :], (n_pot,) + dg0_off.shape
                    )
            if bool(np.any((ts_mu_np != 0.0) | (ts_alpha_np != 0.0))):
                ts_mu = jnp.asarray(ts_mu_np, dtype=float)
                ts_alpha = jnp.asarray(ts_alpha_np, dtype=float)
                ts_pzc = jnp.asarray(ts_pzc_np, dtype=float)
                ts_d = jnp.asarray(ts_d_np, dtype=float)
                extra_fields["transition_state_stark_shift"] = double_layer_stark_shift(
                    pot_arr[:, None],
                    dipole_debye=ts_mu[None, :],
                    polarizability_debye_per_v=ts_alpha[None, :],
                    pzc_v=ts_pzc[None, :],
                    double_layer_thickness_angstrom=ts_d[None, :],
                )
        else:
            batched_fwd = jnp.broadcast_to(
                seed.base_activation_energy[None, :], (n_pot,) + seed.base_activation_energy.shape
            )
            raw_rev = (
                jnp.full_like(seed.base_activation_energy, jnp.nan)
                if seed.reverse_activation_energy is None
                else seed.reverse_activation_energy
            )
            batched_rev = jnp.broadcast_to(raw_rev[None, :], (n_pot,) + raw_rev.shape)
            raw_elec = (
                jnp.zeros_like(seed.base_activation_energy)
                if seed.electrochem_energy_shift is None
                else seed.electrochem_energy_shift
            )
            batched_elec_shift = jnp.broadcast_to(raw_elec[None, :], (n_pot,) + raw_elec.shape)

        def _tile_leaf(leaf: jax.Array) -> jax.Array:
            return jnp.broadcast_to(leaf[None, ...], (n_pot,) + leaf.shape)

        tiled = jax.tree.map(_tile_leaf, seed)
        return cast(
            ThermoKineticParameters,
            dataclasses.replace(
                tiled,
                species_energies=batched_species_energies,
                base_activation_energy=batched_fwd,
                reverse_activation_energy=batched_rev,
                electrochem_energy_shift=batched_elec_shift,
                **extra_fields,
            ),
        )

    def polarization_sweep(
        self,
        potentials: Sequence[float] | jax.Array,
        *,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
        site_density_per_cm2: float,
        pH: float | None = None,
        temperature: float | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        initial_guess: jax.Array | None = None,
        warm_start: bool = True,
        uncompensated_resistance_ohm_m2: float = 0.0,
        product_reactions: Mapping[str, Mapping[str, float]] | None = None,
        compute_faradaic_efficiencies: bool = False,
        compute_reaction_orders: bool = False,
        reaction_order_species: Sequence[str] | None = None,
        compute_ph_order: bool = False,
        compute_drc: bool = False,
    ) -> PolarizationResult:
        """Sweep U, solve steady state at each point, record j, coverages, and diagnostics."""

        potentials_arr = np.asarray(potentials, dtype=float)
        r_u = float(uncompensated_resistance_ohm_m2)
        if not np.isfinite(r_u) or r_u < 0.0:
            raise ValueError("uncompensated_resistance_ohm_m2 must be finite and non-negative")
        n_labels = list(self.network.reaction_labels)
        surface_names = [self.network.species_names[i] for i in self.adsorbate_indices]
        resolved_temperature = float(self.temperature if temperature is None else temperature)
        resolved_ph = float(self.pH if pH is None else pH)

        if potentials_arr.size == 0:
            empty = jnp.zeros((0,), dtype=float)
            return PolarizationResult(
                potentials=jnp.asarray(potentials_arr, dtype=float),
                current_densities=empty,
                rates_per_step={label: empty for label in n_labels},
                coverages={name: empty for name in surface_names},
                temperature=resolved_temperature,
                pH=resolved_ph,
                applied_potentials=jnp.asarray(potentials_arr, dtype=float) if r_u > 0.0 else None,
                interfacial_potentials=(
                    jnp.asarray(potentials_arr, dtype=float) if r_u > 0.0 else None
                ),
                partial_currents=(
                    {} if (product_reactions is not None or compute_faradaic_efficiencies) else None
                ),
                faradaic_efficiencies=(
                    {} if (product_reactions is not None or compute_faradaic_efficiencies) else None
                ),
                reaction_orders={} if compute_reaction_orders else None,
                ph_reaction_order=empty if compute_ph_order else None,
                drc={label: empty for label in n_labels} if compute_drc else None,
            )

        n_vector = self._coerce_n_electrons_vector(n_electrons)
        gpp_vec = self._coerce_gas_partial_pressures(gas_partial_pressures)
        temp_jax = jnp.asarray(resolved_temperature, dtype=float)
        theta0 = self._project_adsorbates(self._coerce_adsorbate_coverages(initial_guess))

        if r_u > 0.0:
            applied_arr = potentials_arr.copy()
            u_int_list: list[float] = []
            prev_u_int: float | None = None
            prev_theta_ir: jax.Array = theta0
            ir_cache: dict[float, tuple[float, jax.Array]] = {}

            def _eval_j_a_m2(u_s: float) -> float:
                u_key = float(u_s)
                if u_key in ir_cache:
                    return ir_cache[u_key][0]
                p_u = self.parameters_at_potential_ph(
                    potential=u_key,
                    pH=resolved_ph,
                    temperature=resolved_temperature,
                )
                th_u, st_u = self.solve_steady_state_coverages_with_status(
                    initial_guess=prev_theta_ir,
                    parameters=p_u,
                    temperature=resolved_temperature,
                    gas_partial_pressures=gpp_vec,
                )
                if bool(st_u.converged) and bool(jnp.all(jnp.isfinite(th_u))):
                    r_u_vec = self.net_rates_array(
                        th_u,
                        parameters=p_u,
                        temperature=resolved_temperature,
                        gas_partial_pressures=gpp_vec,
                    )
                    j_acm2 = float(
                        -_ELEMENTARY_CHARGE_C
                        * float(site_density_per_cm2)
                        * jnp.sum(n_vector * r_u_vec)
                    )
                    j_am2 = 1.0e4 * j_acm2
                else:
                    j_am2 = float("nan")
                ir_cache[u_key] = (j_am2, th_u)
                return j_am2

            for u_app in applied_arr:
                ir_cache.clear()
                ir_res = solve_ir_drop(
                    float(u_app),
                    r_u,
                    _eval_j_a_m2,
                    initial_surface_potential_v=prev_u_int,
                )
                u_sol = float(ir_res.surface_potential_v)
                u_int_list.append(u_sol)
                prev_u_int = u_sol
                if u_sol in ir_cache and bool(jnp.all(jnp.isfinite(ir_cache[u_sol][1]))):
                    prev_theta_ir = ir_cache[u_sol][1]
            interfacial_arr = np.asarray(u_int_list, dtype=float)
        else:
            applied_arr = potentials_arr
            interfacial_arr = potentials_arr

        potentials_jax = jnp.asarray(interfacial_arr, dtype=float)
        stacked_params = self._batch_potential_parameters(
            potentials_jax,
            temperature=resolved_temperature,
            pH=resolved_ph,
        )
        n_pot = int(interfacial_arr.shape[0])

        if warm_start:
            kernel_cache: dict[tuple[int, int], Any] | None = getattr(
                self, "_polarization_scan_jit_cache", None
            )
            if kernel_cache is None:
                kernel_cache = {}
                self._polarization_scan_jit_cache = kernel_cache
            cache_key = (n_pot, int(gpp_vec.shape[0]))
            scan_fn = kernel_cache.get(cache_key)
            if scan_fn is None:

                def _run_scan(
                    theta_init: jax.Array,
                    params_seq: ThermoKineticParameters,
                    temp_in: jax.Array,
                    gpp_in: jax.Array,
                ) -> tuple[jax.Array, jax.Array]:
                    def _step(
                        carry_theta: jax.Array,
                        params_row: ThermoKineticParameters,
                    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
                        theta_sol, _iters, converged, residual, _m = (
                            self._solve_steady_state_coverages_with_iterations(
                                initial_guess=carry_theta,
                                parameters=params_row,
                                temperature=temp_in,
                                gas_partial_pressures=gpp_in,
                                max_iterations=64,
                                tolerance=1.0e-10,
                                solver_method="newton",
                            )
                        )
                        flux_scale = self._flux_scale_array(
                            theta_sol,
                            parameters=params_row,
                            temperature=temp_in,
                            gas_partial_pressures=gpp_in,
                        )
                        is_conv = converged | (residual <= jnp.maximum(flux_scale, 1.0) * 1.0e-12)
                        is_conv = is_conv & jnp.all(jnp.isfinite(theta_sol))

                        def _ptc_rescue() -> tuple[jax.Array, jax.Array]:
                            th_p, _it_p, conv_p, res_p = self._solve_steady_state_ptc(
                                initial_guess=carry_theta,
                                parameters=params_row,
                                temperature=temp_in,
                                gas_partial_pressures=gpp_in,
                                max_iterations=120,
                                tolerance=1.0e-10,
                            )
                            return th_p, conv_p | (res_p <= jnp.maximum(flux_scale, 1.0) * 1.0e-11)

                        theta_sol, is_conv = jax.lax.cond(
                            is_conv,
                            lambda: (theta_sol, is_conv),
                            _ptc_rescue,
                        )
                        is_conv = is_conv & jnp.all(jnp.isfinite(theta_sol))
                        next_carry = jax.lax.cond(
                            is_conv,
                            lambda: theta_sol,
                            lambda: carry_theta,
                        )
                        return next_carry, (theta_sol, is_conv)

                    _, (thetas, conv_mask) = jax.lax.scan(_step, theta_init, params_seq)
                    return thetas, conv_mask

                scan_fn = jax.jit(_run_scan)
                kernel_cache[cache_key] = scan_fn

            thetas_jax, converged_jax = scan_fn(theta0, stacked_params, temp_jax, gpp_vec)
            thetas_np = np.array(thetas_jax, dtype=float, copy=True)
            converged_np = np.array(converged_jax, dtype=bool, copy=True)
        else:
            press_batch = jnp.broadcast_to(gpp_vec[None, :], (n_pot, int(gpp_vec.shape[0])))
            temps_batch = jnp.full((n_pot,), resolved_temperature, dtype=float)
            batch_res = self.solve_steady_state_condition_batch(
                temperatures=temps_batch,
                gas_partial_pressures=press_batch,
                parameters=stacked_params,
                initial_guess=theta0,
                solver_method="multi_guess",
                n_guesses=4,
            )
            thetas_np = np.array(batch_res.coverages, dtype=float, copy=True)
            converged_np = np.array(batch_res.converged, dtype=bool, copy=True)

        # Fallback to eager full "auto" pipeline ONLY on the subset of potentials that did not converge.
        unconverged_potentials: list[float] = []
        if not bool(np.all(converged_np)):
            guess: Any = initial_guess
            # Solve at the interfacial (iR-corrected) potentials so the fallback
            # reproduces the same kinetic conditions as the batched parameters.
            for idx, u in enumerate(interfacial_arr):
                if converged_np[idx]:
                    if warm_start:
                        guess = jnp.asarray(thetas_np[idx], dtype=float)
                    continue
                clone = self._sweep_clone(float(u))
                clone.pH = resolved_ph
                runtime_params = clone.build_runtime_parameters(
                    temperature=resolved_temperature,
                    potential=float(u),
                    pH=resolved_ph,
                )
                theta_fb, solve_status = clone.solve_steady_state_coverages_with_status(
                    initial_guess=guess,
                    parameters=runtime_params,
                    temperature=resolved_temperature,
                    gas_partial_pressures=gas_partial_pressures,
                )
                thetas_np[idx] = np.asarray(theta_fb, dtype=float)
                converged_np[idx] = bool(solve_status.converged)
                if solve_status.converged and warm_start:
                    guess = theta_fb
                elif not solve_status.converged:
                    unconverged_potentials.append(float(u))

        if unconverged_potentials:
            warnings.warn(
                "polarization_sweep: steady state did not converge at potentials "
                f"{unconverged_potentials}; currents and coverages at those points "
                "may be unreliable",
                stacklevel=2,
            )

        rates_eval_cache: dict[tuple[int, int], Any] | None = getattr(
            self, "_polarization_rates_jit_cache", None
        )
        if rates_eval_cache is None:
            rates_eval_cache = {}
            self._polarization_rates_jit_cache = rates_eval_cache
        eval_key = (n_pot, int(gpp_vec.shape[0]))
        eval_fn = rates_eval_cache.get(eval_key)
        if eval_fn is None:
            eval_fn = jax.jit(
                lambda th_b, p_b, t_in, g_in: jax.vmap(
                    lambda th, p: self.net_rates_array(
                        th,
                        parameters=p,
                        temperature=t_in,
                        gas_partial_pressures=g_in,
                    ),
                    in_axes=(0, 0),
                )(th_b, p_b)
            )
            rates_eval_cache[eval_key] = eval_fn

        thetas_final = jnp.asarray(thetas_np, dtype=float)
        rates_batch = eval_fn(thetas_final, stacked_params, temp_jax, gpp_vec)
        n_vector = self._coerce_n_electrons_vector(n_electrons)
        j_batch = (
            -float(_ELEMENTARY_CHARGE_C)
            * float(site_density_per_cm2)
            * jnp.sum(rates_batch * n_vector[None, :], axis=1)
        )

        rates_per_step = {label: rates_batch[:, i] for i, label in enumerate(n_labels)}
        coverages_by_name = {name: thetas_final[:, i] for i, name in enumerate(surface_names)}

        partial_currents_out: dict[str, jax.Array] | None = None
        fe_out: dict[str, jax.Array] | None = None
        if product_reactions is not None or compute_faradaic_efficiencies:
            rxn_to_idx = {label: i for i, label in enumerate(n_labels)}
            j_steps = (
                -float(_ELEMENTARY_CHARGE_C)
                * float(site_density_per_cm2)
                * rates_batch
                * n_vector[None, :]
            )
            if product_reactions is None:
                n_vec_np = np.asarray(n_vector, dtype=float)
                partial_currents_out = {
                    label: j_steps[:, i]
                    for i, label in enumerate(n_labels)
                    if abs(float(n_vec_np[i])) > 0.0
                }
                if not partial_currents_out:
                    partial_currents_out = {
                        label: j_steps[:, i] for i, label in enumerate(n_labels)
                    }
            else:
                partial_currents_out = {}
                for prod_name, w_map in product_reactions.items():
                    unknown_rxns = set(w_map) - set(rxn_to_idx)
                    if unknown_rxns:
                        raise ValueError(
                            f"unknown reactions {sorted(unknown_rxns)!r} in product_reactions[{prod_name!r}]"
                        )
                    has_nonzero_ne = any(
                        abs(float(n_vector[rxn_to_idx[r_lbl]])) > 0.0 for r_lbl in w_map
                    )
                    acc = jnp.zeros((n_pot,), dtype=float)
                    for r_lbl, weight in w_map.items():
                        r_idx = rxn_to_idx[r_lbl]
                        if has_nonzero_ne:
                            acc = acc + float(weight) * j_steps[:, r_idx]
                        else:
                            acc = acc + (
                                -float(_ELEMENTARY_CHARGE_C)
                                * float(site_density_per_cm2)
                                * float(weight)
                                * rates_batch[:, r_idx]
                            )
                    partial_currents_out[str(prod_name)] = acc
            fe_out = {
                name: jnp.asarray(val, dtype=float)
                for name, val in _compute_faradaic_efficiencies(partial_currents_out).items()
            }

        reaction_orders_out: dict[str, jax.Array] | None = None
        ph_order_out: jax.Array | None = None
        drc_out: dict[str, jax.Array] | None = None
        if compute_reaction_orders or compute_ph_order or compute_drc:
            reaction_orders_out, ph_order_out, drc_out = self._compute_polarization_sensitivities(
                potentials_u=potentials_jax,
                thetas=thetas_final,
                stacked_params=stacked_params,
                n_vector=n_vector,
                site_density_per_cm2=float(site_density_per_cm2),
                temperature=resolved_temperature,
                pH=resolved_ph,
                gas_partial_pressures=gpp_vec,
                compute_orders=bool(compute_reaction_orders),
                order_species=reaction_order_species,
                compute_ph=bool(compute_ph_order),
                compute_drc=bool(compute_drc),
            )

        return PolarizationResult(
            potentials=jnp.asarray(potentials_arr, dtype=float),
            current_densities=j_batch,
            rates_per_step=rates_per_step,
            coverages=coverages_by_name,
            temperature=resolved_temperature,
            pH=resolved_ph,
            applied_potentials=jnp.asarray(applied_arr, dtype=float) if r_u > 0.0 else None,
            interfacial_potentials=(
                jnp.asarray(interfacial_arr, dtype=float) if r_u > 0.0 else None
            ),
            partial_currents=partial_currents_out,
            faradaic_efficiencies=fe_out,
            reaction_orders=reaction_orders_out,
            ph_reaction_order=ph_order_out,
            drc=drc_out,
        )

    def _compute_polarization_sensitivities(
        self,
        *,
        potentials_u: jax.Array,
        thetas: jax.Array,
        stacked_params: ThermoKineticParameters,
        n_vector: jax.Array,
        site_density_per_cm2: float,
        temperature: float,
        pH: float,
        gas_partial_pressures: jax.Array,
        compute_orders: bool,
        order_species: Sequence[str] | None,
        compute_ph: bool,
        compute_drc: bool,
    ) -> tuple[dict[str, jax.Array] | None, jax.Array | None, dict[str, jax.Array] | None]:
        n_pot = int(thetas.shape[0])
        n_ads = int(self.n_adsorbates)
        n_rxns = len(self.network.reaction_labels)
        gas_species = tuple(self.gas_species)
        log_gpp0 = jnp.log(jnp.maximum(gas_partial_pressures, 1.0e-300))
        ph_val = jnp.asarray(pH, dtype=float)
        temp_jax = jnp.asarray(temperature, dtype=float)
        eye_ads = jnp.eye(n_ads, dtype=float) if n_ads > 0 else jnp.zeros((0, 0), dtype=float)

        def _log_abs_j(
            th_in: jax.Array,
            u_in: jax.Array,
            p_base: ThermoKineticParameters,
            log_shift: jax.Array,
            log_gpp: jax.Array,
            ph_in: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            p_ph = (
                self.parameters_at_potential_ph(potential=u_in, pH=ph_in, temperature=temp_jax)
                if compute_ph and self.reactions
                else p_base
            )
            rev_pre = (
                p_ph.prefactor_log
                if p_ph.reverse_prefactor_log is None
                else p_ph.reverse_prefactor_log
            )
            p_pert = dataclasses.replace(
                p_ph,
                prefactor_log=p_ph.prefactor_log + log_shift,
                reverse_prefactor_log=rev_pre + log_shift,
            )
            gpp = jnp.exp(log_gpp)
            rates = self.net_rates_array(
                th_in,
                parameters=p_pert,
                temperature=temp_jax,
                gas_partial_pressures=gpp,
            )
            j_val = (
                -float(_ELEMENTARY_CHARGE_C)
                * float(site_density_per_cm2)
                * jnp.sum(n_vector * rates)
            )
            log_j = jnp.log(jnp.abs(j_val) + 1.0e-300)
            src = self.surface_source_terms(
                th_in,
                parameters=p_pert,
                temperature=temp_jax,
                gas_partial_pressures=gpp,
            )
            return log_j, src

        def _row_sensitivities(
            th_row: jax.Array,
            u_row: jax.Array,
            p_row: ThermoKineticParameters,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            th_a = jax.lax.stop_gradient(th_row)
            zero_shift = jnp.zeros((n_rxns,), dtype=float)

            def _g_only(th_v: jax.Array) -> jax.Array:
                return _log_abs_j(th_v, u_row, p_row, zero_shift, log_gpp0, ph_val)[0]

            def _f_only(th_v: jax.Array) -> jax.Array:
                return _log_abs_j(th_v, u_row, p_row, zero_shift, log_gpp0, ph_val)[1]

            if n_ads > 0:
                dg_dth = jax.grad(_g_only)(th_a)
                jac_th = jax.jacfwd(_f_only)(th_a)
                adj = jnp.linalg.solve(jac_th.T + 1.0e-18 * eye_ads, dg_dth)
            else:
                adj = jnp.zeros((0,), dtype=float)

            def _lagrangian(
                log_shift: jax.Array,
                log_gpp: jax.Array,
                ph_in: jax.Array,
            ) -> jax.Array:
                g_v, f_v = _log_abs_j(th_a, u_row, p_row, log_shift, log_gpp, ph_in)
                if n_ads > 0:
                    return g_v - jnp.dot(jax.lax.stop_gradient(adj), f_v)
                return g_v

            d_shift, d_gpp, d_ph = jax.grad(_lagrangian, argnums=(0, 1, 2))(
                zero_shift, log_gpp0, ph_val
            )
            return d_shift, d_gpp, d_ph

        d_shifts, d_gpps, d_phs = jax.jit(jax.vmap(_row_sensitivities, in_axes=(0, 0, 0)))(
            thetas, potentials_u, stacked_params
        )

        orders_out: dict[str, jax.Array] | None = None
        if compute_orders:
            requested = tuple(gas_species if order_species is None else order_species)
            unknown = set(requested) - set(gas_species)
            if unknown:
                raise ValueError(f"Unknown gas species {sorted(unknown)!r}; known={gas_species!r}")
            orders_out = {
                sp_name: (
                    d_gpps[:, gas_species.index(sp_name)]
                    if n_pot > 0
                    else jnp.zeros((0,), dtype=float)
                )
                for sp_name in requested
            }
        ph_out = d_phs if compute_ph else None
        drc_out = (
            {label: d_shifts[:, idx] for idx, label in enumerate(self.network.reaction_labels)}
            if compute_drc
            else None
        )
        return orders_out, ph_out, drc_out

    def tafel_analysis(
        self,
        result: PolarizationResult,
        *,
        eta_window: tuple[float, float],
        equilibrium_potential: float = 0.0,
    ) -> TafelFitResult:
        """Linear fit of overpotential vs. log10|j| over ``eta_window`` (V).

        Returns Tafel slope in mV/dec, exchange current density j0 (A/cm²)
        from the intercept, and the fit's coefficient of determination.
        """

        potentials = np.asarray(result.potentials)
        eta = potentials - float(equilibrium_potential)
        j = np.asarray(result.current_densities)
        abs_j = np.abs(j)

        lo, hi = (float(eta_window[0]), float(eta_window[1]))
        if lo > hi:
            lo, hi = hi, lo
        mask = (eta >= lo) & (eta <= hi) & (abs_j > 0.0)
        if mask.sum() < 2:
            raise ValueError(
                f"Tafel window {eta_window!r} contains <2 valid points "
                f"(found {int(mask.sum())})."
            )
        log_j = np.log10(abs_j[mask])
        eta_selected = eta[mask]
        slope_v_per_dec, intercept_v = np.polyfit(log_j, eta_selected, 1)
        predicted = slope_v_per_dec * log_j + intercept_v
        ss_res = float(np.sum((eta_selected - predicted) ** 2))
        ss_tot = float(np.sum((eta_selected - eta_selected.mean()) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
        j0 = 10.0 ** (-intercept_v / slope_v_per_dec) if slope_v_per_dec != 0.0 else float("nan")
        return TafelFitResult(
            tafel_slope_mV_per_dec=float(slope_v_per_dec * 1000.0),
            exchange_current_density=float(j0),
            eta_window=(lo, hi),
            r_squared=float(r_squared),
        )
