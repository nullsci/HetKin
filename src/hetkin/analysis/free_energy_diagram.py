"""Free energy diagram extraction from mean-field microkinetic models."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import jax.numpy as jnp

from hetkin.core.thermo import _state_energies, activation_barriers

if TYPE_CHECKING:
    from hetkin.core.types import ReactionNetwork, ThermoKineticParameters
    from hetkin.meanfield.model import MicrokineticModel


@dataclass(frozen=True, slots=True)
class FreeEnergyStep:
    """One elementary step's energy profile."""

    label: str
    G_IS: float
    G_TS: float
    G_FS: float


@dataclass(frozen=True, slots=True)
class FreeEnergyDiagram:
    """Complete FED for a mechanism at specific conditions."""

    steps: tuple[FreeEnergyStep, ...]
    temperature: float
    reference_energy: float


def _compute_steps(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
) -> list[FreeEnergyStep]:
    """Build per-reaction energy steps from network arrays and parameters."""

    initial_state, final_state = _state_energies(network, parameters.species_energies)
    zero_coverages = jnp.zeros((network.n_species,), dtype=float)
    barriers = activation_barriers(network, parameters, zero_coverages)

    steps: list[FreeEnergyStep] = []
    for i, label in enumerate(network.reaction_labels):
        g_is = float(initial_state[i])
        g_fs = float(final_state[i])
        barrier_val = float(barriers[i])
        g_ts = (
            g_is + barrier_val if math.isfinite(barrier_val) and barrier_val > 0.0 else float("nan")
        )
        steps.append(FreeEnergyStep(label=label, G_IS=g_is, G_TS=g_ts, G_FS=g_fs))
    return steps


def compute_free_energy_diagram(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    reference_state: str | None = None,
) -> FreeEnergyDiagram:
    """Compute a free energy diagram from a MicrokineticModel.

    For each reaction step *i*:

    - ``G_IS`` = reactant species energies summed via stoichiometric coefficients
    - ``G_FS`` = product species energies summed similarly
    - ``G_TS`` = ``G_IS`` + forward activation barrier (``NaN`` if barrierless)

    Parameters
    ----------
    model:
        A configured :class:`MicrokineticModel`.
    parameters:
        Override the model's built-in kinetic parameters.
    temperature:
        Override the model's temperature (used for dynamic thermo models).
    reference_state:
        Reaction label whose initial state energy is set to zero; all other
        energies are shifted accordingly.
    """

    resolved_temperature = model.temperature if temperature is None else float(temperature)
    resolved_parameters = model.build_runtime_parameters(
        parameters=parameters,
        temperature=resolved_temperature,
    )

    steps = _compute_steps(model.network, resolved_parameters)

    reference_energy = 0.0
    if reference_state is not None:
        matched = [s for s in steps if s.label == reference_state]
        if not matched:
            raise ValueError(
                f"reference_state {reference_state!r} not found among reaction labels: "
                f"{[s.label for s in steps]}"
            )
        reference_energy = matched[0].G_IS
        shifted: list[FreeEnergyStep] = []
        for s in steps:
            shifted_ts = s.G_TS - reference_energy if math.isfinite(s.G_TS) else float("nan")
            shifted.append(
                FreeEnergyStep(
                    label=s.label,
                    G_IS=s.G_IS - reference_energy,
                    G_TS=shifted_ts,
                    G_FS=s.G_FS - reference_energy,
                )
            )
        steps = shifted

    return FreeEnergyDiagram(
        steps=tuple(steps),
        temperature=resolved_temperature,
        reference_energy=reference_energy,
    )
