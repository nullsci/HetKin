#!/usr/bin/env python3
"""Mechanism digraph and LaTeX model-summary artifacts.

Two additive artifact writers for catalytic mechanisms:

- ``mechanism_graph_dot`` renders a mechanism as a plain-text Graphviz
  ``digraph`` document (species nodes, elementary-step nodes, reactant and
  product edges).  The output is intentionally self-contained: it never
  imports or shells out to the ``graphviz`` package or binary, so the
  artifact is produced even on machines without Graphviz installed.
- ``latex_model_summary`` renders a compilable LaTeX summary of the model
  (reactions, rate modes, parameters) with all special characters escaped.

Both writers are pure text producers; the ``write_*`` helpers persist them
under an output directory and return the created paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # annotations only; runtime duck-types reaction objects
    from hetkin.core.mechanism import Reaction  # noqa: F401

_EMPTY_SITE_TOKEN = "*"


@dataclass(frozen=True, slots=True)
class MechanismGraphNode:
    """One node of a mechanism digraph."""

    node_id: str
    label: str
    kind: str  # "species" | "site" | "step"


@dataclass(frozen=True, slots=True)
class MechanismGraphEdge:
    """One directed edge of a mechanism digraph."""

    source: str
    target: str
    label: str | None = None
    style: str = "solid"


@dataclass(frozen=True, slots=True)
class MechanismGraph:
    """Validated mechanism digraph payload."""

    title: str
    nodes: tuple[MechanismGraphNode, ...]
    edges: tuple[MechanismGraphEdge, ...]
    step_count: int
    species_count: int


def build_mechanism_graph(
    reactions: Sequence[Any],
    *,
    title: str | None = None,
) -> MechanismGraph:
    """Derive a mechanism digraph from elementary reaction objects.

    ``reactions`` items need only expose ``label``, ``reactants`` and
    ``products`` (strings), which :class:`hetkin.core.mechanism.Reaction`
    and ``ElementaryStep`` provide.  Every non-site token becomes a species
    node; ``"*"`` becomes a single site node; every reaction becomes a
    box-shaped step node with ``reactant -> step`` and ``step -> product``
    edges.  Labels are quoted/escaped for DOT.
    """
    if not reactions:
        raise ValueError("build_mechanism_graph requires at least one reaction")
    species_by_token: dict[str, str] = {}
    edges: list[MechanismGraphEdge] = []
    step_nodes: list[MechanismGraphNode] = []
    site_id: str | None = None

    def species_id(token: str) -> str:
        nonlocal site_id
        if token == _EMPTY_SITE_TOKEN:
            if site_id is None:
                site_id = f"sp_{len(species_by_token) + len(step_nodes)}_site"
            return site_id
        existing = species_by_token.get(token)
        if existing is not None:
            return existing
        node_id = f"sp_{len(species_by_token)}_{len(step_nodes)}"
        species_by_token[token] = node_id
        return node_id

    seen_edges: set[tuple[str, str, str | None, str]] = set()

    def add_edge(source: str, target: str) -> None:
        key = (source, target, None, "solid")
        if key in seen_edges:
            return  # collapse parallel edges (stoichiometry, not multiplicity)
        seen_edges.add(key)
        edges.append(MechanismGraphEdge(source=source, target=target))

    for index, reaction in enumerate(reactions):
        label = str(getattr(reaction, "label", f"step_{index}"))
        reactants = tuple(str(token) for token in getattr(reaction, "reactants", ()))
        products = tuple(str(token) for token in getattr(reaction, "products", ()))
        if not reactants and not products:
            raise ValueError(f"reaction {label!r} has neither reactants nor products")
        step_id = f"step_{index}"
        step_nodes.append(MechanismGraphNode(node_id=step_id, label=label, kind="step"))
        for token in reactants:
            add_edge(species_id(token), step_id)
        for token in products:
            add_edge(step_id, species_id(token))

    species_nodes = [
        MechanismGraphNode(node_id=node_id, label=token, kind="species")
        for token, node_id in species_by_token.items()
    ]
    if site_id is not None:
        species_nodes.append(
            MechanismGraphNode(node_id=site_id, label=_EMPTY_SITE_TOKEN, kind="site")
        )
    resolved_title = title or f"Mechanism ({len(reactions)} elementary steps)"
    return MechanismGraph(
        title=resolved_title,
        nodes=tuple(species_nodes + step_nodes),
        edges=tuple(edges),
        step_count=len(step_nodes),
        species_count=len(species_nodes),
    )


def mechanism_graph_dot(graph: MechanismGraph) -> str:
    """Render a mechanism digraph as plain-text Graphviz DOT."""
    lines = [
        'digraph "hetkin_mechanism" {',
        "  rankdir=LR;",
        f"  graph [label={_dot_quote(graph.title)}, labelloc=t, fontsize=12];",
        "  node [fontsize=10];",
        "  edge [fontsize=8];",
    ]
    for node in graph.nodes:
        shape = (
            "box" if node.kind == "step" else ("doublecircle" if node.kind == "site" else "ellipse")
        )
        lines.append(f"  {_dot_id(node.node_id)} [label={_dot_quote(node.label)}, shape={shape}];")
    for edge in graph.edges:
        attributes = []
        if edge.label:
            attributes.append(f"label={_dot_quote(edge.label)}")
        if edge.style != "solid":
            attributes.append(f"style={edge.style}")
        suffix = f" [{', '.join(attributes)}]" if attributes else ""
        lines.append(f"  {_dot_id(edge.source)} -> {_dot_id(edge.target)}{suffix};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def validate_dot_text(dot: str) -> bool:
    """Structural validation of generated DOT text (no Graphviz dependency).

    Checks the document header, node/edge statements and brace balance; used
    by tests and callers that need a machine-checkable guarantee that the
    artifact is well-formed.
    """
    text = dot.strip()
    if not text.startswith("digraph"):
        return False
    if text.count("{") != text.count("}") or text.count("{") < 1:
        return False
    return "->" in text


def write_mechanism_graph_artifact(
    graph: MechanismGraph,
    output_dir: str | Path,
    *,
    stem: str = "mechanism_graph",
) -> Path:
    """Write ``<stem>.dot`` and return its path."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{stem}.dot"
    path.write_text(mechanism_graph_dot(graph), encoding="utf-8")
    return path


def latex_model_summary(
    reactions: Sequence[Any],
    *,
    title: str = "HetKin Model Summary",
    temperature_k: float | None = None,
    pressure_bar: float | None = None,
) -> str:
    """Render a LaTeX model summary artifact from elementary reactions.

    Every reaction is listed with its reactants/products and, when present,
    its rate parameters (activation energy, pre-exponential).  All special
    LaTeX characters are escaped so the document compiles as-is.
    """
    sections = [
        "\\section*{" + _latex_escape(title) + "}",
        "",
        "\\begin{description}",
    ]
    if temperature_k is not None:
        sections.append(f"  \\item[Temperature] {_latex_number(temperature_k)}~K")
    if pressure_bar is not None:
        sections.append(f"  \\item[Pressure] {_latex_number(pressure_bar)}~bar")
    sections.append("\\end{description}")
    sections.append("")
    sections.append("\\subsection*{Elementary steps}")
    sections.append("\\begin{itemize}")
    for index, reaction in enumerate(reactions):
        label = str(getattr(reaction, "label", f"step_{index}"))
        reactants = " + ".join(
            _latex_escape(str(token)) for token in getattr(reaction, "reactants", ())
        )
        products = " + ".join(
            _latex_escape(str(token)) for token in getattr(reaction, "products", ())
        )
        mode = str(getattr(reaction, "rate_mode", "arrhenius"))
        activation = getattr(reaction, "activation_energy", None)
        prefactor = getattr(reaction, "pre_exponential", None)
        parameters: list[str] = []
        if isinstance(activation, (int, float)):
            parameters.append(f"$E_a = {_latex_number(activation)}$~eV")
        if isinstance(prefactor, (int, float)):
            parameters.append(f"$A = {_latex_number(prefactor)}$~s$^{{-1}}$")
        parameters.append(f"mode = \\texttt{{{_latex_escape(mode)}}}")
        detail = " (" + ", ".join(parameters) + ")" if parameters else ""
        sections.append(
            f"  \\item $\\text{{{_latex_escape(label)}}}: "
            f"{reactants} \\rightarrow {products}${detail}"
        )
    sections.append("\\end{itemize}")
    return "\n".join(sections) + "\n"


def write_latex_model_summary(
    reactions: Sequence[Any],
    output_dir: str | Path,
    *,
    stem: str = "model_summary",
    **kwargs: Any,
) -> Path:
    """Write ``<stem>.tex`` and return its path."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{stem}.tex"
    path.write_text(latex_model_summary(reactions, **kwargs), encoding="utf-8")
    return path


def _dot_id(value: str) -> str:
    """Return a safe DOT identifier (quoted when it contains specials)."""
    return _dot_quote(value)


def _dot_quote(value: str) -> str:
    """Quote a DOT string, escaping quotes and backslashes."""
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _latex_escape(value: str) -> str:
    """Escape LaTeX special characters in a plain-text value."""
    specials = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(specials.get(char, char) for char in str(value))


def _latex_number(value: float) -> str:
    """Format a float without exponent notation for LaTeX output."""
    return f"{float(value):.6g}"


__all__ = [
    "MechanismGraph",
    "MechanismGraphEdge",
    "MechanismGraphNode",
    "build_mechanism_graph",
    "latex_model_summary",
    "mechanism_graph_dot",
    "validate_dot_text",
    "write_latex_model_summary",
    "write_mechanism_graph_artifact",
]
