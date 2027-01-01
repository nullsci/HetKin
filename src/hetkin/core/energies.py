#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Atomic reference energy conversions via composition-matrix linear algebra.

Formation energies and atomic reference (element) energies are linked by the
composition matrix ``C``: for species ``i`` with composition vector ``C_i``
(atoms of each element), ``E_form_i = C_i . E_ref``.  Recovering ``E_ref``
from a set of formation energies is therefore a small linear system, solved
here with ``jnp.linalg.solve`` (square) or ``jnp.linalg.lstsq``
(over-/under-determined).  All functions are pure array transforms, trivially
``jit``/``vmap`` compatible; the only Python-level work is formula parsing,
which happens before any array is built.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import cast

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

#: Element symbols that can never be a sub-symbol of a longer one; used to
#: split formulas like ``"H2O"`` into ``{H: 2, O: 1}``.
_ELEMENT_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")

_DEFAULT_ELEMENT_ORDER: tuple[str, ...] = ("H", "C", "N", "O", "S", "Cl", "F", "Br", "I", "P")


def parse_formula(formula: str) -> dict[str, float]:
    """Parse a chemical formula into ``{element: count}``.

    Supports plain element-count notation (``"H2O"``, ``"CO2"``, ``"CH4"``,
    ``"O"``) and fractional counts (``"O0.5"``).  Parenthesised groups are not
    supported; an explicit error is raised for anything that does not parse so
    a malformed formula can never silently produce an empty composition.

    Parameters
    ----------
    formula:
        Chemical formula string, e.g. ``"H2O"``.  Empty string / ``"*"``
        (a bare site) returns an empty composition.

    Returns
    -------
    dict[str, float]
        Element-count mapping.
    """
    normalized = str(formula).strip()
    if not normalized or normalized in {"*", "s"}:
        return {}
    if "(" in normalized or ")" in normalized:
        raise ValueError(f"formula {formula!r} uses unsupported parenthesised groups")
    counts: dict[str, float] = {}
    position = 0
    while position < len(normalized):
        match = _ELEMENT_TOKEN_RE.match(normalized, position)
        if match is None:
            raise ValueError(f"formula {formula!r} cannot be parsed at position {position}")
        element, count_text = match.groups()
        count = float(count_text) if count_text else 1.0
        counts[element] = counts.get(element, 0.0) + count
        position = match.end()
    return dict(counts)


def formula_element_order(
    formulas: Sequence[str],
    elements: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Element order implied by a set of formulas.

    ``elements`` wins (missing elements appended in first-seen order);
    otherwise :data:`_DEFAULT_ELEMENT_ORDER` filtered to the elements present,
    followed by any remaining elements in first-seen order.  This is the same
    ordering :func:`formula_element_counts` uses for its columns.
    """
    parsed = [parse_formula(formula) for formula in formulas]
    present: list[str] = []
    for composition in parsed:
        for element in composition:
            if element not in present:
                present.append(element)
    ordered: list[str] = []
    if elements is not None:
        ordered = list(elements)
        ordered.extend(element for element in present if element not in ordered)
    else:
        ordered = [element for element in _DEFAULT_ELEMENT_ORDER if element in present]
        ordered.extend(element for element in present if element not in ordered)
    return tuple(ordered)


def formula_element_counts(
    formulas: Sequence[str],
    elements: Sequence[str] | None = None,
) -> jax.Array:
    """Build a ``(n_species, n_elements)`` composition matrix from formulas.

    Parameters
    ----------
    formulas:
        One formula per species (row of the matrix).
    elements:
        Ordered element list defining the columns.  Defaults to
        :func:`formula_element_order` (the default element order extended
        with any elements actually present in the formulas).

    Returns
    -------
    jax.Array
        Composition matrix ``C`` with ``C[i, a]`` = atoms of element ``a`` in
        species ``i``.
    """
    parsed = [parse_formula(formula) for formula in formulas]
    ordered = formula_element_order(formulas, elements=elements)
    matrix = jnp.zeros((len(formulas), len(ordered)), dtype=float)
    for row, composition in enumerate(parsed):
        for element, count in composition.items():
            matrix = matrix.at[row, ordered.index(element)].set(count)
    return matrix


def build_composition_matrix(
    species_composition: Mapping[str, Mapping[str, float]],
    elements: Sequence[str] | None = None,
) -> jax.Array:
    """Composition matrix from an explicit per-species element-count mapping.

    ``species_composition`` maps species names to ``{element: count}`` maps;
    the returned rows follow the caller's iteration order (insertion order of
    the mapping).  ``elements`` pins the column order, as in
    :func:`formula_element_counts`.
    """
    formulas: list[str] = []
    for composition in species_composition.values():
        parts = sorted(composition.items(), key=lambda item: item[0])
        formula = "".join(f"{element}{count:g}" for element, count in parts)
        formulas.append(formula if formula else "*")
    return formula_element_counts(formulas, elements=elements)


def reference_energies_from_formation_energies(
    composition_matrix: jax.Array,
    formation_energies: jax.Array,
    *,
    rcond: float = 1.0e-12,
) -> jax.Array:
    """Recover atomic reference energies from per-species formation energies.

    Solves ``C @ E_ref = E_form``: a square non-singular composition matrix is
    inverted exactly with ``jnp.linalg.solve``; otherwise the least-squares
    minimum-norm solution is used (``jnp.linalg.lstsq``), which is the natural
    choice when more species than elements pin down a consistent reference
    set.

    Parameters
    ----------
    composition_matrix:
        ``(n_species, n_elements)`` composition matrix.
    formation_energies:
        ``(n_species,)`` formation energies in eV.
    rcond:
        Singular-value cutoff for the least-squares branch (relative to the
        largest singular value).

    Returns
    -------
    jax.Array
        ``(n_elements,)`` atomic reference energies in eV.
    """
    composition = jnp.asarray(composition_matrix, dtype=float)
    energies = jnp.asarray(formation_energies, dtype=float)
    n_species, n_elements = composition.shape
    if n_species == n_elements:
        return cast(jax.Array, jnp.linalg.solve(composition, energies))
    if n_species == 0 or n_elements == 0:
        return jnp.zeros((n_elements,), dtype=float)
    return jnp.linalg.lstsq(composition, energies, rcond=rcond)[0]


def formation_energies_from_reference_energies(
    composition_matrix: jax.Array,
    reference_energies: jax.Array,
) -> jax.Array:
    """Forward direction: formation energies from atomic reference energies.

    ``E_form = C @ E_ref``.  Purely linear algebra, ``jit``-compatible.
    """
    composition = jnp.asarray(composition_matrix, dtype=float)
    references = jnp.asarray(reference_energies, dtype=float)
    return composition @ references


def element_amounts_to_species_amounts(
    composition_matrix: jax.Array,
    element_amounts: jax.Array,
    *,
    rcond: float = 1.0e-12,
) -> jax.Array:
    """Distribute an element budget over species: solve ``C @ n = N``.

    Used by the isochoric pressure closure in the mean-field solver, where the
    remaining gas-phase element inventory must be mapped back to per-species
    amounts (partial pressures).  Square non-singular composition matrices are
    inverted exactly; otherwise the least-squares minimum-norm split is used.

    Parameters
    ----------
    composition_matrix:
        ``(n_species, n_elements)`` composition matrix.
    element_amounts:
        ``(n_elements,)`` element budget.
    rcond:
        Singular-value cutoff for the least-squares branch.

    Returns
    -------
    jax.Array
        ``(n_species,)`` species amounts consistent with the element budget.
    """
    composition = jnp.asarray(composition_matrix, dtype=float)
    amounts = jnp.asarray(element_amounts, dtype=float)
    n_species, n_elements = composition.shape
    if n_species == n_elements:
        return cast(jax.Array, jnp.linalg.solve(composition, amounts))
    if n_species == 0 or n_elements == 0:
        return jnp.zeros((n_species,), dtype=float)
    return jnp.linalg.lstsq(composition, amounts, rcond=rcond)[0]
