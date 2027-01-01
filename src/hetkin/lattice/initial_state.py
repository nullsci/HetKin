#!/usr/bin/env python3
"""
Coverage-targeted initial states for lattice KMC.

Seeds a lattice with random occupation matching prescribed species
coverages (for equilibration runs and temperature-programmed starting
points).  Multi-dentate species are placed denticity-consistently: every
instance occupies ``denticity`` lattice sites connected according to the
species' adsorption pattern, so the seeded state is physically realizable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.lattice.multidentate import MultidentateSpecies
from hetkin.schema.lattice import KMCCoverageSeedDef

if TYPE_CHECKING:
    from hetkin.lattice.engine import EventDrivenKMC


@dataclass(frozen=True, slots=True)
class CoverageSeedSpec:
    """Target coverages plus RNG seed for initial-state seeding.

    ``coverage`` maps surface-species tokens to target fractional
    coverages (sum must not exceed 1; the remainder stays empty).  The
    placement RNG is a ``numpy`` generator seeded by ``seed``, so the
    seeded state is fully reproducible.
    """

    coverage: dict[str, float]
    seed: int = 0

    def __post_init__(self) -> None:
        coverage = {str(token): float(fraction) for token, fraction in self.coverage.items()}
        if not coverage:
            raise ValueError("coverage seed must name at least one species")
        total = 0.0
        for token, fraction in coverage.items():
            if not 0.0 <= fraction <= 1.0:
                raise ValueError(f"coverage seed fraction for {token!r} must be in [0, 1]")
            total += fraction
        if total > 1.0 + 1e-9:
            raise ValueError(f"coverage seed fractions sum to {total:.3f} > 1")
        object.__setattr__(self, "coverage", coverage)
        object.__setattr__(self, "seed", int(self.seed))

    @classmethod
    def from_schema(cls, seed_def: KMCCoverageSeedDef) -> CoverageSeedSpec:
        """Build a runtime seed spec from its canonical schema definition."""
        return cls(coverage=seed_def.coverage, seed=seed_def.seed)


def _target_counts(
    coverage: Mapping[str, float],
    n_sites: int,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Distribute site counts to the target coverages (largest remainder).

    Only the fractional part of the requested quotas is rounded up; the
    leftover lattice fraction (``1 - sum(coverage)``) always stays empty.
    """
    tokens = tuple(coverage.keys())
    quotas = [float(coverage[token]) * n_sites for token in tokens]
    counts = [int(q) for q in quotas]
    remaining = int(round(sum(quotas))) - sum(counts)
    if remaining > 0:
        order = sorted(
            range(len(tokens)),
            key=lambda idx: (quotas[idx] - counts[idx], idx),
            reverse=True,
        )
        for idx in order[:remaining]:
            counts[idx] += 1
    return tokens, {token: count for token, count in zip(tokens, counts, strict=True)}


def seed_coverage_initial_state(
    kmc: EventDrivenKMC,
    *,
    coverage: Mapping[str, float],
    seed: int = 0,
    multidentate: Mapping[str, MultidentateSpecies] | None = None,
) -> jax.Array:
    """Build a random initial state matching the target coverages.

    Parameters
    ----------
    kmc:
        The KMC instance whose codebook and lattice geometry define the
        placement.
    coverage:
        Mapping from surface-species token to target fractional coverage.
        Every token must be a surface species of ``kmc`` (the empty/site
        token is implicit).  Multi-dentate species must request a number of
        sites divisible by their denticity.
    seed:
        RNG seed for the (reproducible) random placement.
    multidentate:
        Optional mapping from coverage token to
        :class:`~hetkin.lattice.multidentate.MultidentateSpecies` for
        species that occupy several connected sites.  Tokens not listed are
        placed as single-site occupants.

    Returns
    -------
    A fresh ``(n_sites,)`` int32 state array.

    Raises
    ------
    ValueError
        If a target is not reachable: unknown species, non-divisible
        multi-dentate counts, or too few sites/pattern instances left.

    Notes
    -----
    Multi-dentate species are placed before monodentate ones because they
    are geometrically constrained.  The returned array is a *new* state;
    use :func:`apply_coverage_seed` to install it on the KMC instance.
    """
    md_map: Mapping[str, MultidentateSpecies] = dict(multidentate or {})
    if not coverage:
        raise ValueError("coverage seed must name at least one species")
    total = 0.0
    for token, fraction in coverage.items():
        if not 0.0 <= float(fraction) <= 1.0:
            raise ValueError(f"coverage seed fraction for {token!r} must be in [0, 1]")
        total += float(fraction)
    if total > 1.0 + 1e-9:
        raise ValueError(f"coverage seed fractions sum to {total:.3f} > 1")
    species_set = set(kmc.surface_species)
    # Coverage tokens for multi-dentate species are species *names* (their
    # foot species carry the codebook tokens); all other tokens must be
    # surface species of the mechanism.
    unknown = set(coverage) - species_set - set(md_map)
    if unknown:
        raise ValueError(
            f"coverage seed species {sorted(unknown)} are not surface species "
            f"of the mechanism; known: {list(kmc.surface_species)}"
        )
    n_codes = len(kmc._token_to_code)
    for token, md_species in md_map.items():
        for foot in md_species.foot_species:
            if not 0 < int(foot) < n_codes:
                raise ValueError(
                    f"multi-dentate species {token!r} foot code {foot} does "
                    f"not match the KMC species codebook (codes 1..{n_codes - 1})"
                )
    tokens, counts = _target_counts(coverage, kmc.lattice.size)
    vacant = kmc._token_to_code[kmc.site_token]
    rng = np.random.default_rng(seed)
    state = np.zeros((kmc.lattice.size,), dtype=np.int32)

    # 1) Denticity-consistent placement of multi-dentate species first.
    for token in tokens:
        if token not in md_map:
            continue
        md_species = md_map[token]
        denticity = int(md_species.denticity)
        target_sites = counts[token]
        if target_sites % denticity != 0:
            raise ValueError(
                f"coverage target for multi-dentate species {token!r} is "
                f"{target_sites} sites, not divisible by its denticity "
                f"{denticity}"
            )
        n_instances = target_sites // denticity
        if n_instances == 0:
            continue
        from hetkin.lattice.multidentate import build_multidentate_adsorption_pattern
        from hetkin.lattice.pattern_matching import enumerate_pattern_instances

        pattern = build_multidentate_adsorption_pattern(md_species, vacant_code=vacant)
        instances = enumerate_pattern_instances(kmc.lattice, pattern)
        # Foot species are integer codes in the same code space as the KMC
        # codebook (vacant = 0, surface species 1..n in mechanism order).
        foot_codes = np.asarray([int(foot) for foot in md_species.foot_species], dtype=np.int32)
        placed = 0
        for instance_index in rng.permutation(len(instances)):
            if placed >= n_instances:
                break
            instance = instances[instance_index]
            if bool(np.any(state[list(instance)] != vacant)):
                continue
            state[list(instance)] = foot_codes
            placed += 1
        if placed < n_instances:
            raise ValueError(
                f"infeasible coverage target for multi-dentate species "
                f"{token!r}: only {placed}/{n_instances} connected instances "
                f"could be placed"
            )

    # 2) Random single-site placement for the remaining species.
    for token in tokens:
        if token in md_map:
            continue
        target = counts[token]
        if target == 0:
            continue
        empty_sites = np.flatnonzero(state == vacant)
        if len(empty_sites) < target:
            raise ValueError(
                f"infeasible coverage target for {token!r}: need {target} "
                f"empty sites, only {len(empty_sites)} left"
            )
        chosen = rng.choice(empty_sites, size=target, replace=False)
        state[chosen] = kmc._token_to_code[token]
    return jnp.asarray(state, dtype=jnp.int32)


def apply_coverage_seed(
    kmc: EventDrivenKMC,
    *,
    coverage: Mapping[str, float],
    seed: int = 0,
    multidentate: Mapping[str, MultidentateSpecies] | None = None,
) -> None:
    """Seed ``kmc._state`` with a coverage-targeted random occupation.

    The simulation time, step counter, and RNG key of ``kmc`` are left
    untouched, so constructing the KMC with ``random_seed`` and then
    seeding yields a fully reproducible run.
    """
    kmc._state = seed_coverage_initial_state(
        kmc,
        coverage=coverage,
        seed=seed,
        multidentate=multidentate,
    )


__all__ = [
    "CoverageSeedSpec",
    "apply_coverage_seed",
    "seed_coverage_initial_state",
]
