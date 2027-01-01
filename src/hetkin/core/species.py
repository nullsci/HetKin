#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Species-level domain objects.
"""

from dataclasses import dataclass
from enum import Enum
import re


class SpeciesRole(str, Enum):
    """Coarse-grained role used by the new domain model."""

    GAS = "gas"
    SURFACE = "surface"
    SITE = "site"
    ELECTROLYTE = "electrolyte"
    BULK = "bulk"


def infer_species_role(name: str) -> SpeciesRole:
    """Infer a species role from the naming convention used in the tests."""

    normalized = name.strip()
    # Virtual electrochemical species must be checked before generic patterns
    if normalized in {
        "H+",
        "OH-",
        "e-",
        "e",
        "H(e)",
        "H_e",
        "pe_g",
        "ele_g",
        "OH(e)",
        "OH_e",
        "H2O(e)",
        "H2O_e",
    }:
        return SpeciesRole.ELECTROLYTE
    if normalized in {"*", "s", "*_s"}:
        return SpeciesRole.SITE
    if normalized.endswith("(B)"):
        return SpeciesRole.BULK
    if normalized.endswith("_B"):
        return SpeciesRole.BULK
    if re.fullmatch(r"RU\([A-Za-z0-9_]+\)", normalized):
        return SpeciesRole.SITE
    if re.fullmatch(r".+\([A-Za-z0-9_]+\)", normalized):
        return SpeciesRole.SURFACE
    if normalized.endswith("_g"):
        return SpeciesRole.GAS
    if "*" in normalized or normalized.endswith("_s"):
        return SpeciesRole.SURFACE
    return SpeciesRole.GAS


@dataclass(frozen=True, slots=True)
class Species:
    """Chemical species with an inferred or explicit role."""

    name: str
    role: SpeciesRole | None = None

    def __post_init__(self) -> None:
        if self.role is None:
            object.__setattr__(self, "role", infer_species_role(self.name))

    @property
    def is_surface_like(self) -> bool:
        return self.role in {SpeciesRole.SITE, SpeciesRole.SURFACE}

    @property
    def is_site(self) -> bool:
        return self.role is SpeciesRole.SITE

    @property
    def is_gas_like(self) -> bool:
        return self.role is SpeciesRole.GAS

    @property
    def is_bulk_like(self) -> bool:
        return self.role is SpeciesRole.BULK
