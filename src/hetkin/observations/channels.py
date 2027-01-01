"""Explicit observation operator for inference.

An :class:`ChannelObservationModel` is the explicit map from model state (coverages and
net rates) to measured observables::

    y_k(t) = H_k(theta, params) + eps_k

Each :class:`ObservableSpec` defines one observable channel. The first supported
kinds are:

* ``"rate"`` -- a single reaction's net rate (e.g. a TOF measured by product
  quantification).
* ``"current"`` -- a Faradaic current assembled from net rates with per-reaction
  electron counts (``I = -F * A * Gamma * nu * r``; A in cm^2, Gamma in
  mol cm^-2, r the turnover frequency in site^-1 s^-1, so I is in amperes;
  cathodic currents are negative, matching :mod:`hetkin.electrochem`).
* ``"coverage"`` -- a direct surface-coverage measurement (e.g. an operando
  spectroscopy intensity proportional to a species coverage).

Making the observation operator explicit (rather than fitting each instrument
separately) is what lets a single joint likelihood combine Raman + DEMS +
product data, and lets the inference propagate model uncertainty into every
observable at once.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

import jax
import jax.numpy as jnp

from hetkin.core.units import FARADAY

_FARADAY_C_PER_MOL = FARADAY  # C / mol


@dataclass(frozen=True)
class ObservableSpec:
    """One observable channel.

    Parameters
    ----------
    name:
        Unique name for this observable (matches the data keys).
    kind:
        ``"rate"``, ``"current"``, or ``"coverage"``.
    target:
        Reaction label (for ``rate``/``current``) or adsorbate species name
        (for ``coverage``).
    coefficient:
        Multiplicative coefficient. For ``current`` this is the per-reaction
        electron count (nu); for ``rate``/``coverage`` it scales the observable
        (e.g. a spectroscopic proportionality constant). Defaults to 1.
    area_cm2:
        Electrode area in cm^2, used only by ``current``. Defaults to 1.
    site_density_mol_cm2:
        Surface site density in mol/cm^2, required (positive) for ``current``.
        Net rates from ``MicrokineticModel.net_rates_array`` are turnover
        frequencies in site^-1 s^-1, so the site density converts them to
        mol cm^-2 s^-1 before Faraday's law is applied.
    """

    name: str
    kind: str
    target: str
    coefficient: float = 1.0
    area_cm2: float = 1.0
    site_density_mol_cm2: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"rate", "current", "coverage"}:
            raise ValueError(f"unsupported observable kind {self.kind!r}")
        if self.kind == "current":
            if self.site_density_mol_cm2 is None:
                raise ValueError(
                    f"observable {self.name!r} of kind 'current' requires "
                    "site_density_mol_cm2 (mol/cm^2); net rates are site^-1 s^-1 "
                    "and no physics-plausible default exists"
                )
            if not float(self.site_density_mol_cm2) > 0.0:
                raise ValueError(
                    f"observable {self.name!r}: site_density_mol_cm2 must be positive, "
                    f"got {self.site_density_mol_cm2}"
                )


@dataclass(frozen=True)
class ChannelObservationModel:
    """The explicit observation operator ``y_k = H_k(theta, params) + eps_k``.

    Parameters
    ----------
    observables:
        Ordered tuple of :class:`ObservableSpec`.
    """

    observables: tuple[ObservableSpec, ...] = field(default_factory=tuple)

    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.observables)

    def predict(
        self,
        *,
        net_rates: jax.Array,
        reaction_labels: tuple[str, ...],
        coverages: jax.Array,
        adsorbate_names: tuple[str, ...],
    ) -> jax.Array:
        """Evaluate ``H_k`` for every observable channel.

        Returns a vector of predicted observable values, ordered as
        :meth:`names`.
        """

        def _rate_index(label: str) -> int:
            if label not in reaction_labels:
                raise KeyError(
                    f"observable target {label!r} not in reaction labels {reaction_labels}"
                )
            return reaction_labels.index(label)

        def _coverage_index(name: str) -> int:
            if name not in adsorbate_names:
                raise KeyError(f"observable target {name!r} not in adsorbates {adsorbate_names}")
            return adsorbate_names.index(name)

        values: list[jax.Array] = []
        for spec in self.observables:
            if spec.kind == "rate":
                values.append(spec.coefficient * net_rates[_rate_index(spec.target)])
            elif spec.kind == "current":
                # I = -F * A * Gamma * nu * r, with r the turnover frequency
                # (site^-1 s^-1), Gamma the site density (mol cm^-2), A the
                # electrode area (cm^2). The leading minus sign follows the
                # hetkin.electrochem convention: positive electron counts denote
                # electron consumption, so cathodic currents are negative.
                # Units: mol cm^-2 * cm^2 * C mol^-1 * s^-1 -> A.
                site_density = cast(float, spec.site_density_mol_cm2)
                values.append(
                    -spec.coefficient
                    * _FARADAY_C_PER_MOL
                    * spec.area_cm2
                    * float(site_density)
                    * net_rates[_rate_index(spec.target)]
                )
            else:  # coverage
                values.append(spec.coefficient * coverages[_coverage_index(spec.target)])
        return jnp.stack(values)

    def as_dict(self) -> dict[str, object]:
        return {
            "observables": [
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "target": spec.target,
                    "coefficient": spec.coefficient,
                    "area_cm2": spec.area_cm2,
                    "site_density_mol_cm2": spec.site_density_mol_cm2,
                }
                for spec in self.observables
            ]
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ChannelObservationModel:
        raw_observables = data.get("observables", [])
        items = list(raw_observables) if isinstance(raw_observables, (list, tuple)) else []
        specs = tuple(
            ObservableSpec(
                name=str(item["name"]),
                kind=str(item["kind"]),
                target=str(item["target"]),
                coefficient=float(item.get("coefficient", 1.0)),
                area_cm2=float(item.get("area_cm2", 1.0)),
                site_density_mol_cm2=(
                    None
                    if item.get("site_density_mol_cm2") is None
                    else float(item["site_density_mol_cm2"])
                ),
            )
            for item in items
        )
        return cls(observables=specs)
