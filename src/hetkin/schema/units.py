#!/usr/bin/env python3
"""
String unit parsing for canonical schema fields that accept ``float | str``.

External inputs (CatMAP ``.mkm`` files, MKMCXX inputs, kmos INI rate
expressions, tab-separated energy tables) frequently attach units to numeric
values, for example ``"0.5 eV"``, ``"45 kJ/mol"``, or ``"1e13 1/s"``.  This
module resolves such strings to the canonical units used by the schema
(eV, 1/s, bar, K, angstrom) and rejects ambiguous unit strings explicitly.

Design rules
------------

- A bare number (``float`` or numeric string) is always accepted and treated
  as already in canonical units.
- A string with a numeric prefix plus a unit (``"0.5 eV"``) is converted.
- Pure unit strings are parsed by :func:`parse_unit`; they carry no numeric
  value and are rejected by the value-parsing helpers.
- **Ambiguous units are rejected.**  A symbol that is both an SI prefix and a
  unit (``m`` = meter or milli, ``d`` = day or deci, ``h`` = hour or hecto,
  ``a`` = year or atto) is rejected with an explicit error unless the caller
  pins the expected :class:`UnitQuantity`.
- Bare SI prefixes (``"k"``, ``"M"``, ``"T"``, ``"da"``, ``"c"``, ...) are
  rejected: a prefix must be followed by a base unit.
- Compound units such as ``"eV/K"`` or ``"kJ/mol/s"`` are outside the
  supported boundary and are rejected with an explicit error.  The commonly
  used per-mole energy units (``kJ/mol``, ``kcal/mol``, ...) are registered
  as atomic energy units instead.

Canonical conversions
---------------------

- energy: eV (``1 eV = 1.602176634e-19 J``; per-mole energies divide by
  the Avogadro constant)
- frequency: 1/s (Hz and SI prefixed Hz)
- pressure: bar (Pa family, atm, Torr, mmHg)
- temperature: K (Celsius and Fahrenheit supported via affine offset)
- length: angstrom (m, cm, mm, um, nm, pm)
- time: s (ms, us, ns, min, hour, day, year)

Nothing in this module executes solvers or imports third-party unit
libraries; the registry is a small, explicit, closed set.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

EV_PER_J = 1.0 / 1.602176634e-19
AVOGADRO = 6.02214076e23
EV_PER_MOL = EV_PER_J / AVOGADRO


class UnitQuantity(str, Enum):
    """Canonical physical quantities understood by the schema unit registry."""

    ENERGY = "energy"
    FREQUENCY = "frequency"
    PRESSURE = "pressure"
    TEMPERATURE = "temperature"
    LENGTH = "length"
    TIME = "time"


class UnitParseError(ValueError):
    """Base error for unit parsing failures."""


class AmbiguousUnitError(UnitParseError):
    """A unit symbol that cannot be resolved without an explicit quantity."""


class UnknownUnitError(UnitParseError):
    """A unit symbol that is not registered for the requested quantity."""


class BarePrefixError(UnitParseError):
    """An SI prefix with no following base unit."""


@dataclass(frozen=True, slots=True)
class UnitSpec:
    """One resolved unit together with its conversion into canonical units.

    Conversion into the canonical unit of ``quantity`` is

    ``value_canonical = value * factor + offset``

    with ``offset`` non-zero only for affine units such as Celsius.
    """

    symbol: str
    quantity: UnitQuantity
    factor: float
    offset: float = 0.0
    per_mole: bool = False
    aliases: tuple[str, ...] = ()

    @property
    def canonical(self) -> str:
        """Canonical symbol of this unit's quantity (eV, 1/s, bar, K, ...)."""

        return _CANONICAL_SYMBOL[self.quantity]

    def convert(self, value: float) -> float:
        """Convert ``value`` expressed in this unit into canonical units."""

        return float(value) * self.factor + self.offset

    def describe(self) -> str:
        """Human-readable description used in error messages."""

        description = self.symbol
        if self.per_mole:
            description = f"{self.symbol} (per particle, canonical {self.canonical})"
        return f"{description} -> {self.canonical}"


_CANONICAL_SYMBOL: dict[UnitQuantity, str] = {
    UnitQuantity.ENERGY: "eV",
    UnitQuantity.FREQUENCY: "1/s",
    UnitQuantity.PRESSURE: "bar",
    UnitQuantity.TEMPERATURE: "K",
    UnitQuantity.LENGTH: "angstrom",
    UnitQuantity.TIME: "s",
}

# SI prefixes used for decomposition of prefixed symbols (longest first).
_PREFIXES: tuple[tuple[str, float], ...] = (
    ("da", 1.0e1),
    ("y", 1.0e-24),
    ("z", 1.0e-21),
    ("a", 1.0e-18),
    ("f", 1.0e-15),
    ("p", 1.0e-12),
    ("n", 1.0e-9),
    ("u", 1.0e-6),
    ("µ", 1.0e-6),
    ("m", 1.0e-3),
    ("c", 1.0e-2),
    ("d", 1.0e-1),
    ("h", 1.0e2),
    ("k", 1.0e3),
    ("M", 1.0e6),
    ("G", 1.0e9),
    ("T", 1.0e12),
    ("P", 1.0e15),
    ("E", 1.0e18),
)

# Symbols that are both a registered unit and an SI prefix.  Without an
# explicit quantity these are rejected as ambiguous.
_AMBIGUOUS_SYMBOLS = frozenset({"m", "d", "h", "a"})


def _unit(
    symbol: str,
    quantity: UnitQuantity,
    factor: float,
    *,
    offset: float = 0.0,
    per_mole: bool = False,
    aliases: tuple[str, ...] = (),
) -> UnitSpec:
    return UnitSpec(
        symbol=symbol,
        quantity=quantity,
        factor=factor,
        offset=offset,
        per_mole=per_mole,
        aliases=aliases,
    )


_REGISTRY: dict[str, UnitSpec] = {}


def _register(spec: UnitSpec) -> None:
    for name in (spec.symbol, *spec.aliases):
        _REGISTRY.setdefault(name, spec)


def _register_energy(symbol: str, factor: float, *, per_mole: bool = False) -> None:
    _register(
        _unit(symbol, UnitQuantity.ENERGY, factor, per_mole=per_mole, aliases=(symbol.lower(),))
    )


# --- energy (canonical eV) -------------------------------------------------
_register_energy("eV", 1.0)
_register_energy("meV", 1.0e-3)
_register_energy("keV", 1.0e3)
_register_energy("J", EV_PER_J)
_register_energy("kJ", 1.0e3 * EV_PER_J)
_register_energy("cal", 4.184 * EV_PER_J)
_register_energy("kcal", 4.184e3 * EV_PER_J)
_register_energy("Ha", 27.211386245988)
_register_energy("eV/mol", EV_PER_MOL, per_mole=True)
_register_energy("J/mol", EV_PER_J / AVOGADRO, per_mole=True)
_register_energy("kJ/mol", 1.0e3 * EV_PER_J / AVOGADRO, per_mole=True)
_register_energy("cal/mol", 4.184 * EV_PER_J / AVOGADRO, per_mole=True)
_register_energy("kcal/mol", 4.184e3 * EV_PER_J / AVOGADRO, per_mole=True)

# --- frequency (canonical 1/s) ---------------------------------------------
_register(_unit("1/s", UnitQuantity.FREQUENCY, 1.0, aliases=("s-1", "s^-1", "/s", "per_s")))
_register(_unit("Hz", UnitQuantity.FREQUENCY, 1.0, aliases=("hz",)))
_register(_unit("kHz", UnitQuantity.FREQUENCY, 1.0e3))
_register(_unit("MHz", UnitQuantity.FREQUENCY, 1.0e6))
_register(_unit("GHz", UnitQuantity.FREQUENCY, 1.0e9))

# --- pressure (canonical bar) ----------------------------------------------
_register(_unit("bar", UnitQuantity.PRESSURE, 1.0))
_register(_unit("Pa", UnitQuantity.PRESSURE, 1.0e-5))
_register(_unit("kPa", UnitQuantity.PRESSURE, 1.0e-2))
_register(_unit("MPa", UnitQuantity.PRESSURE, 1.0e1))
_register(_unit("GPa", UnitQuantity.PRESSURE, 1.0e4))
_register(_unit("mbar", UnitQuantity.PRESSURE, 1.0e-3))
_register(_unit("hPa", UnitQuantity.PRESSURE, 1.0e-3))
_register(_unit("atm", UnitQuantity.PRESSURE, 1.01325))
_register(_unit("Torr", UnitQuantity.PRESSURE, 1.0 / 750.0616827))
_register(_unit("mmHg", UnitQuantity.PRESSURE, 1.0 / 750.0616827))

# --- temperature (canonical K) ---------------------------------------------
_register(_unit("K", UnitQuantity.TEMPERATURE, 1.0))
_register(_unit("degC", UnitQuantity.TEMPERATURE, 1.0, offset=273.15, aliases=("°C", "degc")))
_register(_unit("degF", UnitQuantity.TEMPERATURE, 5.0 / 9.0, offset=255.372222, aliases=("°F",)))

# --- length (canonical angstrom) --------------------------------------------
_register(_unit("angstrom", UnitQuantity.LENGTH, 1.0, aliases=("Å", "A", "Angstrom")))
_register(_unit("nm", UnitQuantity.LENGTH, 1.0e1))
_register(_unit("pm", UnitQuantity.LENGTH, 1.0e-2))
_register(_unit("m", UnitQuantity.LENGTH, 1.0e10))
_register(_unit("cm", UnitQuantity.LENGTH, 1.0e8))
_register(_unit("mm", UnitQuantity.LENGTH, 1.0e7))
_register(_unit("um", UnitQuantity.LENGTH, 1.0e4))

# --- time (canonical s) -----------------------------------------------------
_register(_unit("s", UnitQuantity.TIME, 1.0, aliases=("sec", "second")))
_register(_unit("ms", UnitQuantity.TIME, 1.0e-3))
_register(_unit("us", UnitQuantity.TIME, 1.0e-6))
_register(_unit("ns", UnitQuantity.TIME, 1.0e-9))
_register(_unit("min", UnitQuantity.TIME, 60.0, aliases=("minute",)))
_register(_unit("h", UnitQuantity.TIME, 3600.0, aliases=("hr", "hour")))
_register(_unit("d", UnitQuantity.TIME, 86400.0, aliases=("day",)))
_register(_unit("a", UnitQuantity.TIME, 31557600.0, aliases=("yr", "year")))

_NUMBER_PREFIX = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*)$")
_NUMERIC_ONLY = re.compile(r"^\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*$")

# Frequency spellings normalized onto the canonical "1/s" unit.
_FREQ_ALIASES = {
    "1/s": "1/s",
    "/s": "1/s",
    "s-1": "1/s",
    "s^-1": "1/s",
    "per_s": "1/s",
    "per s": "1/s",
}


def _supported_symbols(quantity: UnitQuantity | None) -> str:
    if quantity is None:
        return ", ".join(
            f"{spec.symbol} ({spec.quantity.value})"
            for spec in sorted(_REGISTRY.values(), key=lambda s: s.symbol)
        )
    return ", ".join(
        sorted(spec.symbol for spec in _REGISTRY.values() if spec.quantity is quantity)
    )


def _require_quantity(spec: UnitSpec, text: str, quantity: UnitQuantity | None) -> UnitSpec:
    """Return ``spec`` if it satisfies the requested quantity, else raise."""

    if quantity is not None and spec.quantity is not quantity:
        raise UnknownUnitError(
            f"unit {text!r} resolves to {spec.quantity.value}, "
            f"expected {quantity.value}; supported {quantity.value} units: "
            f"{_supported_symbols(quantity)}"
        )
    return spec


def parse_unit(text: str, *, quantity: UnitQuantity | None = None) -> UnitSpec:
    """Resolve one unit string (``"eV"``, ``"kJ/mol"``, ``"1/s"``, ...).

    Parameters
    ----------
    text:
        The unit string.  Leading ``"1/"`` and ``"/"`` are normalized for
        frequency units (``"1/s"``, ``"/s"``).
    quantity:
        Optional expected quantity.  When provided, ambiguity between
        quantities is resolved in its favour and mismatched quantities are
        rejected.  When omitted, a symbol registered under exactly one
        quantity is accepted and symbols registered under several
        interpretations are rejected as ambiguous.

    Returns
    -------
    UnitSpec
        Resolved unit with its canonical conversion factor.

    Raises
    ------
    AmbiguousUnitError
        The symbol is ambiguous without an explicit quantity.
    UnknownUnitError
        The symbol is not registered for the requested quantity.
    BarePrefixError
        The symbol is a bare SI prefix with no base unit.
    UnitParseError
        Compound or otherwise unsupported unit strings.
    """
    if not isinstance(text, str):
        raise TypeError(f"unit must be a string, got {type(text).__name__}")
    raw = text.strip()
    if not raw:
        raise UnitParseError("unit string must not be empty")

    if raw in _FREQ_ALIASES:
        return _require_quantity(_REGISTRY["1/s"], text, quantity)

    if raw in _AMBIGUOUS_SYMBOLS:
        if quantity is not None:
            for spec in _REGISTRY.values():
                if spec.symbol == raw and spec.quantity is quantity:
                    return spec
        raise AmbiguousUnitError(
            f"unit {text!r} is ambiguous: it is both an SI prefix and a registered unit "
            "('m': meter or milli, 'd': day or deci, 'h': hour or hecto, 'a': year or atto); "
            "pass quantity= to resolve"
        )

    literal = _REGISTRY.get(raw)
    if literal is not None:
        return _require_quantity(literal, text, quantity)

    symbol = raw
    if symbol.startswith("1/") or symbol.startswith("/"):
        # "1/s", "1/s", "/s" family: only the aliases above are supported;
        # any other leading-slash form is a compound unit.
        raise UnitParseError(
            f"unit {text!r} is not supported; use '1/s', '/s', 's-1', 's^-1' or 'Hz' "
            "for frequency"
        )

    if "/" in symbol or "*" in symbol:
        # Compound units are outside the supported boundary.  Per-mole
        # energy units are registered atomically, so any other slash-bearing
        # symbol is genuinely compound.
        raise UnitParseError(
            f"compound unit {text!r} is not supported; supported energy forms include "
            "'kJ/mol', 'kcal/mol' and non-compound symbols such as 'eV', 'Hz', 'bar', 'K'"
        )

    # Try SI-prefix decomposition (longest prefix first).
    for prefix, prefix_factor in _PREFIXES:
        if not symbol.startswith(prefix):
            continue
        rest = symbol[len(prefix) :]
        if not rest:
            raise BarePrefixError(
                f"unit {text!r} is a bare SI prefix ({prefix}); a prefix must be followed "
                "by a base unit such as 'kJ', 'meV', 'MHz', 'kPa'"
            )
        base = _REGISTRY.get(rest)
        if base is None:
            continue
        if quantity is not None and base.quantity is not quantity:
            continue
        if base.offset != 0.0:
            # Affine bases (degC/degF) are never decomposed; they contain no
            # ASCII prefix symbol, so this branch is defensive only.
            continue
        return _unit(
            symbol=f"{prefix}{base.symbol}",
            quantity=base.quantity,
            factor=prefix_factor * base.factor,
            per_mole=base.per_mole,
        )

    if quantity is not None:
        raise UnknownUnitError(
            f"unknown {quantity.value} unit {text!r}; supported: {_supported_symbols(quantity)}"
        )
    raise UnknownUnitError(f"unknown unit {text!r}; supported: {_supported_symbols(None)}")


def convert_value(value: float, unit: str | UnitSpec, *, quantity: UnitQuantity) -> float:
    """Convert ``value`` expressed in ``unit`` into the canonical unit of ``quantity``."""

    spec = unit if isinstance(unit, UnitSpec) else parse_unit(unit, quantity=quantity)
    if spec.quantity is not quantity:
        raise UnitParseError(f"unit {spec.symbol!r} is {spec.quantity.value}, not {quantity.value}")
    return spec.convert(value)


def _split_value_and_unit(value: float | str) -> tuple[float, str | None]:
    """Split a numeric string into (number, unit-or-None)."""

    if isinstance(value, bool):
        raise TypeError("numeric value must not be a boolean")
    if isinstance(value, (int, float)):
        return float(value), None
    if not isinstance(value, str):
        raise TypeError(f"quantified value must be a float or str, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError("quantified value string must not be empty")
    if _NUMERIC_ONLY.match(text):
        return float(text), None
    match = _NUMBER_PREFIX.match(text)
    if match is None or not match.group(2).strip():
        raise UnitParseError(
            f"quantified value {value!r} must be a bare number (canonical units) or a "
            "number followed by a unit such as '0.5 eV', '45 kJ/mol', '1e13 1/s'"
        )
    return float(match.group(1)), match.group(2).strip()


def parse_quantity(
    value: float | str,
    *,
    quantity: UnitQuantity,
    field_name: str = "value",
) -> float:
    """Parse one schema field value that accepts ``float | str``.

    A bare number is treated as already in canonical units.  A string with a
    numeric prefix (``"0.5 eV"``, ``"45 kJ/mol"``, ``"1e13 1/s"``) is
    converted into canonical units.  A string with no numeric prefix raises
    :class:`UnitParseError`.
    """

    try:
        number, unit = _split_value_and_unit(value)
    except UnitParseError as exc:
        raise UnitParseError(f"{field_name}: {exc}") from exc
    if unit is None:
        return number
    try:
        spec = parse_unit(unit, quantity=quantity)
    except UnitParseError as exc:
        raise UnitParseError(f"{field_name}: {exc}") from exc
    if spec.quantity is not quantity:
        raise UnitParseError(
            f"{field_name}: unit {unit!r} is {spec.quantity.value}, " f"expected {quantity.value}"
        )
    return spec.convert(number)


def parse_energy_ev(value: float | str, *, field_name: str = "energy") -> float:
    """Parse an energy field into canonical eV (accepts ``float | str``)."""

    return parse_quantity(value, quantity=UnitQuantity.ENERGY, field_name=field_name)


def parse_frequency_per_s(value: float | str, *, field_name: str = "frequency") -> float:
    """Parse a frequency field into canonical 1/s (accepts ``float | str``)."""

    return parse_quantity(value, quantity=UnitQuantity.FREQUENCY, field_name=field_name)


def parse_pressure_bar(value: float | str, *, field_name: str = "pressure") -> float:
    """Parse a pressure field into canonical bar (accepts ``float | str``)."""

    return parse_quantity(value, quantity=UnitQuantity.PRESSURE, field_name=field_name)


def parse_temperature_k(value: float | str, *, field_name: str = "temperature") -> float:
    """Parse a temperature field into canonical K (accepts ``float | str``)."""

    return parse_quantity(value, quantity=UnitQuantity.TEMPERATURE, field_name=field_name)


def parse_length_angstrom(value: float | str, *, field_name: str = "length") -> float:
    """Parse a length field into canonical angstrom (accepts ``float | str``)."""

    return parse_quantity(value, quantity=UnitQuantity.LENGTH, field_name=field_name)


def list_supported_units(quantity: UnitQuantity | None = None) -> tuple[str, ...]:
    """Return the supported unit symbols, optionally filtered by quantity."""

    specs = (spec for spec in _REGISTRY.values() if quantity is None or spec.quantity is quantity)
    return tuple(sorted({spec.symbol for spec in specs}))


__all__ = [
    "AVOGADRO",
    "AmbiguousUnitError",
    "BarePrefixError",
    "EV_PER_J",
    "EV_PER_MOL",
    "UnitParseError",
    "UnitQuantity",
    "UnitSpec",
    "UnknownUnitError",
    "convert_value",
    "list_supported_units",
    "parse_energy_ev",
    "parse_frequency_per_s",
    "parse_length_angstrom",
    "parse_pressure_bar",
    "parse_quantity",
    "parse_temperature_k",
    "parse_unit",
]
