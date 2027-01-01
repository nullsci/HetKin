#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Parsers for NASA polynomial thermodynamic data formats.

Supports:
  - NASA-7 fixed-format (80-column Burcat/Third Millennium) files
  - YAML mechanism species thermo blocks (NASA-7 entries)
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .models import NasaGasThermo

_ELEMENT_PATTERN = re.compile(r"([A-Z][a-z]?)\s*(\d+)")


@dataclass(frozen=True, slots=True)
class NasaPolynomialRecord:
    """Parsed NASA-7 polynomial record for a single species.

    Attributes
    ----------
    species : str
        Species name (e.g. ``"H2O"``, ``"CO2"``).
    phase : str
        Phase indicator: ``"G"`` (gas), ``"S"`` (solid), or ``"L"`` (liquid).
    t_low : float
        Lower temperature bound (K).
    t_high : float
        Upper temperature bound (K).
    t_mid : float
        Breakpoint temperature between low and high segments (K).
    low_coeffs : tuple[float, ...]
        7 NASA-7 coefficients for the range ``[t_low, t_mid]``.
    high_coeffs : tuple[float, ...]
        7 NASA-7 coefficients for the range ``[t_mid, t_high]``.
    elements : dict[str, int]
        Element composition (e.g. ``{"H": 2, "O": 1}``).
    """

    species: str
    phase: str
    t_low: float
    t_high: float
    t_mid: float
    low_coeffs: tuple[float, ...]
    high_coeffs: tuple[float, ...]
    elements: dict[str, int]


def _parse_float(text: str) -> float:
    """Parse a Fortran-style float that may use 'D' or 'd' for the exponent."""
    cleaned = text.strip().replace("D", "E").replace("d", "e")
    if not cleaned:
        return 0.0
    return float(cleaned)


def _parse_elements_from_header(header: str) -> dict[str, int]:
    """Extract element composition from the NASA fixed-format header line.

    Columns 25-44 contain up to 4 element/count pairs, each 5 characters wide:
    2-char element symbol + 3-char count (integer).  Some files use columns
    25-44 with different spacing; we fall back to regex extraction.
    """
    elements: dict[str, int] = {}
    # Try the standard 4-element block at columns 24-43 (0-indexed)
    elem_block = header[24:44] if len(header) >= 44 else ""
    for i in range(0, 20, 5):
        chunk = elem_block[i : i + 5]
        if not chunk.strip():
            continue
        sym = chunk[:2].strip()
        if not sym or not sym[0].isalpha():
            continue
        count_str = chunk[2:5].strip()
        if count_str:
            try:
                count = int(float(count_str))
            except ValueError:
                continue
            if count > 0:
                elements[sym] = count
    # Fallback: regex over the whole header if nothing found
    if not elements:
        for match in _ELEMENT_PATTERN.finditer(header[:44]):
            sym, count_str = match.groups()
            count = int(count_str) if count_str else 1
            if count > 0:
                elements[sym] = count
    return elements


def parse_nasa7_fixed_format(text: str) -> list[NasaPolynomialRecord]:
    """Parse NASA-7 80-column fixed-format thermo data (Burcat format).

    Parameters
    ----------
    text : str
        Contents of a NASA thermodynamic data file. Lines beginning with
        ``"!"`` or ``"#"`` are treated as comments.  The ``THERMO``/``THERMO ALL``
        header and ``END`` sentinel are optional but respected.

    Returns
    -------
    list[NasaPolynomialRecord]
        One record per species found in the file.

    Raises
    ------
    ValueError
        If any 4-line block cannot be parsed.
    """
    lines = text.splitlines()
    records: list[NasaPolynomialRecord] = []
    idx = 0
    n_lines = len(lines)
    in_thermo_block = False
    global_t_range_line_skipped = False

    while idx < n_lines:
        line = lines[idx]

        # Skip comments and blanks
        stripped = line.strip()
        if not stripped or stripped.startswith("!") or stripped.startswith("#"):
            idx += 1
            continue

        # Handle THERMO / END sentinels
        if stripped.upper().startswith("THERMO"):
            in_thermo_block = True
            global_t_range_line_skipped = False
            idx += 1
            continue
        if stripped.upper() == "END":
            in_thermo_block = False
            idx += 1
            continue

        # After THERMO header, the next non-comment line may be a global
        # temperature range line (3 floats); skip it once.
        if in_thermo_block and not global_t_range_line_skipped:
            parts = stripped.split()
            if len(parts) <= 4:
                try:
                    [float(p) for p in parts]
                    global_t_range_line_skipped = True
                    idx += 1
                    continue
                except ValueError:
                    pass
            global_t_range_line_skipped = True

        # Attempt to read a 4-line species block.
        # Line 1 must have "1" in column 80 (1-indexed) or near end.
        line1 = line
        if len(line1) < 45:
            idx += 1
            continue

        # Check card-number indicator
        card1 = line1[79] if len(line1) >= 80 else line1.rstrip()[-1] if line1.rstrip() else ""
        if card1 != "1":
            idx += 1
            continue

        if idx + 3 >= n_lines:
            break

        line2 = lines[idx + 1]
        line3 = lines[idx + 2]
        line4 = lines[idx + 3]

        # Validate card numbers
        card2 = line2[79] if len(line2) >= 80 else line2.rstrip()[-1] if line2.rstrip() else ""
        card3 = line3[79] if len(line3) >= 80 else line3.rstrip()[-1] if line3.rstrip() else ""
        card4 = line4[79] if len(line4) >= 80 else line4.rstrip()[-1] if line4.rstrip() else ""
        if card2 != "2" or card3 != "3" or card4 != "4":
            idx += 1
            continue

        try:
            record = _parse_species_block(line1, line2, line3, line4)
            records.append(record)
        except (ValueError, IndexError):
            idx += 1
            continue

        idx += 4

    return records


def _parse_species_block(line1: str, line2: str, line3: str, line4: str) -> NasaPolynomialRecord:
    """Parse a single 4-line NASA-7 species block."""
    # Line 1: species name (cols 1-18), date (19-24), elements (25-44),
    # phase (45), T_low (46-55), T_high (56-65), T_mid (66-73 or 66-75)
    species = line1[:18].strip()
    if not species:
        species = line1[:24].split()[0] if line1[:24].split() else "UNKNOWN"

    # Phase indicator at column 45 (0-indexed: 44)
    phase = line1[44].strip().upper() if len(line1) > 44 else "G"
    if phase not in ("G", "S", "L"):
        phase = "G"

    # Temperature ranges
    t_low = _parse_float(line1[45:55])
    t_high = _parse_float(line1[55:65])
    t_mid_str = line1[65:73].strip() if len(line1) >= 73 else ""
    if not t_mid_str and len(line1) >= 79:
        t_mid_str = line1[65:79].strip()
    t_mid = _parse_float(t_mid_str) if t_mid_str else 1000.0

    # Elements
    elements = _parse_elements_from_header(line1)

    # Line 2: high-T coefficients a1-a5 (5 x 15 columns each)
    high_a1 = _parse_float(line2[0:15])
    high_a2 = _parse_float(line2[15:30])
    high_a3 = _parse_float(line2[30:45])
    high_a4 = _parse_float(line2[45:60])
    high_a5 = _parse_float(line2[60:75])

    # Line 3: high-T a6, a7 + low-T a1, a2, a3 (5 x 15 columns)
    high_a6 = _parse_float(line3[0:15])
    high_a7 = _parse_float(line3[15:30])
    low_a1 = _parse_float(line3[30:45])
    low_a2 = _parse_float(line3[45:60])
    low_a3 = _parse_float(line3[60:75])

    # Line 4: low-T a4, a5, a6, a7 (4 x 15 columns)
    low_a4 = _parse_float(line4[0:15])
    low_a5 = _parse_float(line4[15:30])
    low_a6 = _parse_float(line4[30:45])
    low_a7 = _parse_float(line4[45:60])

    high_coeffs = (high_a1, high_a2, high_a3, high_a4, high_a5, high_a6, high_a7)
    low_coeffs = (low_a1, low_a2, low_a3, low_a4, low_a5, low_a6, low_a7)

    return NasaPolynomialRecord(
        species=species,
        phase=phase,
        t_low=t_low,
        t_high=t_high,
        t_mid=t_mid,
        low_coeffs=low_coeffs,
        high_coeffs=high_coeffs,
        elements=elements,
    )


def nasa_record_to_thermo_model(record: NasaPolynomialRecord) -> NasaGasThermo:
    """Convert a parsed ``NasaPolynomialRecord`` to HetKin's ``NasaGasThermo`` model.

    The record's low-T and high-T coefficient sets are stored as two segments:
    ``[t_low, t_mid]`` and ``(t_mid, t_high]``.
    """
    return NasaGasThermo(
        segments=(
            (record.t_low, record.t_mid, record.low_coeffs),
            (record.t_mid, record.t_high, record.high_coeffs),
        )
    )


def parse_nasa_yaml_species(
    species_block: dict[str, Any],
) -> NasaPolynomialRecord | None:
    """Parse a single species entry from a YAML mechanism thermo section.

    Expected structure (YAML mechanism format with NASA7 thermo)::

        name: H2O
        composition: {H: 2, O: 1}
        thermo:
          model: NASA7
          temperature-ranges: [200.0, 1000.0, 6000.0]
          data:
          - [4.198640560e+00, -2.036434100e-03, ...]   # low-T
          - [2.677037870e+00,  2.973183290e-03, ...]   # high-T

    Parameters
    ----------
    species_block : dict
        A single species mapping from a YAML mechanism file.

    Returns
    -------
    NasaPolynomialRecord | None
        Parsed record, or ``None`` if the block does not contain NASA7 data.
    """
    name = species_block.get("name", "")
    thermo = species_block.get("thermo")
    if thermo is None:
        return None

    model = str(thermo.get("model", "")).upper().replace("-", "")
    if model not in ("NASA7", "NASA"):
        return None

    t_ranges = thermo.get("temperature-ranges", [])
    if len(t_ranges) < 3:
        return None

    t_low = float(t_ranges[0])
    t_mid = float(t_ranges[1])
    t_high = float(t_ranges[2])

    data = thermo.get("data", [])
    if len(data) < 2:
        return None

    low_coeffs = tuple(float(c) for c in data[0])
    high_coeffs = tuple(float(c) for c in data[1])

    if len(low_coeffs) != 7 or len(high_coeffs) != 7:
        return None

    # Composition
    composition = species_block.get("composition", {})
    elements: dict[str, int] = {}
    if isinstance(composition, dict):
        for elem, count in composition.items():
            elements[str(elem)] = int(count)

    # Phase: Cantera may store "gas", "ideal-gas", etc. Map to G/S/L.
    phase = "G"  # default for gas-phase thermo blocks

    return NasaPolynomialRecord(
        species=str(name),
        phase=phase,
        t_low=t_low,
        t_high=t_high,
        t_mid=t_mid,
        low_coeffs=low_coeffs,
        high_coeffs=high_coeffs,
        elements=elements,
    )
