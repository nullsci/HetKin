#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Symbolic reaction-expression parsing utilities.
"""

from __future__ import annotations

import re

from .types import ReactionEquation, ReactionTerm

_ARROWS: tuple[tuple[str, bool], ...] = (("<->", True), ("<=>", True), ("->", False), ("=>", False))


def _split_reaction_arrow(expression: str) -> tuple[str, str, bool]:
    for arrow, reversible in _ARROWS:
        if arrow in expression:
            reactants, products = expression.split(arrow, maxsplit=1)
            return reactants.strip(), products.strip(), reversible
    raise ValueError(f"Unsupported reaction expression: {expression!r}")


def _parse_term(token: str) -> ReactionTerm:
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Empty reaction term")

    match = re.match(r"^(?:(\d+(?:\.\d+)?)\s*)?(.+)$", cleaned)
    if match is None:
        raise ValueError(f"Could not parse reaction term: {token!r}")

    coefficient_token, species = match.groups()
    coefficient = float(coefficient_token) if coefficient_token is not None else 1.0
    return ReactionTerm(species=species.strip(), coefficient=coefficient)


def _parse_side(side: str) -> tuple[ReactionTerm, ...]:
    if not side:
        return tuple()
    return tuple(_parse_term(token) for token in re.split(r"\s+\+\s+", side))


def parse_reaction_equation(expression: str, *, label: str | None = None) -> ReactionEquation:
    """Parse an elementary step string (``->`` / ``<->`` arrow notation) into stoichiometric terms."""

    reactant_side, product_side, reversible = _split_reaction_arrow(expression.strip())
    return ReactionEquation(
        label=label or expression.strip(),
        reactants=_parse_side(reactant_side),
        products=_parse_side(product_side),
        reversible=reversible,
    )
