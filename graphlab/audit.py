"""The napkin-test auditor: does every node deserve to exist?

The most common graph failure is turning "summarize this PDF" into a
five-node graph with a fetcher, a chunker, a summarizer, a reviewer, and a
formatter. A node earns its place only if it represents a real specialty --
a different model, a different toolset, or a genuinely separate role like a
read-only reviewer. Steps you could inline into an existing loop are not
nodes.

Filters implemented here:

- napkin test: if you can't draw the graph on a napkin, it's too complex;
- collapse candidates: if collapsing two nodes into one loses nothing (same
  model, linear handoff, no branching between them), they were never two
  nodes;
- token economics: a single agent burns roughly 4x the tokens of a chat
  interaction, and multi-agent systems burn roughly 15x -- every node you
  add multiplies that;
- the decision rule: reach for a graph when the work splits into genuine
  specialties, needs parallel fan-out, needs different models per step, or
  needs failure isolation and auditable routing. Otherwise, stay in the loop.
"""

from dataclasses import dataclass

from .graph import END, Graph

# rule-of-thumb token multipliers relative to a plain chat interaction
TOKEN_MULTIPLIER = {"chat": 1.0, "single_agent": 4.0, "multi_agent": 15.0}

NAPKIN_MAX_NODES = 6
NAPKIN_MAX_EDGES = 9


@dataclass(frozen=True)
class Finding:
    kind: str  # napkin | collapse | cost | verdict
    message: str


def model_nodes(graph: Graph) -> list[str]:
    return [n.name for n in graph.nodes.values() if n.model != "code"]


def estimated_multiplier(graph: Graph) -> float:
    """Rough token cost vs. a single chat interaction."""
    k = len(model_nodes(graph))
    if k == 0:
        return 0.0
    if k == 1:
        return TOKEN_MULTIPLIER["single_agent"]
    # interpolate toward the multi-agent figure; three or more model nodes
    # is squarely "multi-agent"
    return min(
        TOKEN_MULTIPLIER["multi_agent"],
        TOKEN_MULTIPLIER["single_agent"]
        + (TOKEN_MULTIPLIER["multi_agent"] - TOKEN_MULTIPLIER["single_agent"]) * (k - 1) / 2.0,
    )


def collapse_candidates(graph: Graph) -> list[tuple[str, str]]:
    """Pairs (a, b) where b adds nothing a's loop couldn't inline.

    Criteria: a -> b is unconditional, it is a's only outgoing edge, it is
    b's only incoming edge, and both nodes run on the same model. Same model
    + linear handoff + no branching = one node pretending to be two.
    """
    pairs = []
    for e in graph.edges:
        if e.condition is not None or e.dst == END:
            continue
        a, b = e.src, e.dst
        if len(graph.out_edges(a)) != 1 or len(graph.in_edges(b)) != 1:
            continue
        if graph.nodes[a].model == graph.nodes[b].model:
            pairs.append((a, b))
    return pairs


def graph_is_justified(graph: Graph) -> tuple[bool, list[str]]:
    """The decision rule. Returns (justified, reasons)."""
    reasons = []
    models = {n.model for n in graph.nodes.values() if n.model != "code"}
    if len(models) > 1:
        reasons.append(f"different models per step ({', '.join(sorted(models))})")
    for name in graph.nodes:
        uncond_out = [e for e in graph.out_edges(name) if e.condition is None and e.dst != END]
        if len(uncond_out) > 1:
            reasons.append(f"parallel fan-out at '{name}'")
            break
    if any(e.condition is not None for e in graph.edges):
        reasons.append("auditable conditional routing")
    if any("review" in n.specialty.lower() for n in graph.nodes.values()):
        reasons.append("failure isolation via an independent reviewer")
    # a lone conditional edge is not enough by itself
    justified = len(reasons) >= 2
    return justified, reasons


def audit(graph: Graph) -> list[Finding]:
    findings: list[Finding] = []

    n_nodes, n_edges = len(graph.nodes), len(graph.edges)
    if n_nodes > NAPKIN_MAX_NODES or n_edges > NAPKIN_MAX_EDGES:
        findings.append(
            Finding(
                "napkin",
                f"{n_nodes} nodes / {n_edges} edges -- if you can't draw it on a "
                "napkin, it's too complex",
            )
        )

    for a, b in collapse_candidates(graph):
        findings.append(
            Finding(
                "collapse",
                f"'{a}' -> '{b}': same model, linear handoff, no branching; "
                "collapsing them loses nothing, so they were never two nodes",
            )
        )

    mult = estimated_multiplier(graph)
    findings.append(
        Finding(
            "cost",
            f"{len(model_nodes(graph))} model node(s): expect roughly "
            f"{mult:.0f}x the tokens of a chat interaction"
            + (" (multi-agent territory)" if mult >= TOKEN_MULTIPLIER["multi_agent"] else ""),
        )
    )

    justified, reasons = graph_is_justified(graph)
    if justified:
        findings.append(Finding("verdict", "graph justified: " + "; ".join(reasons)))
    else:
        findings.append(
            Finding(
                "verdict",
                "stay in the loop: "
                + (
                    "; ".join(reasons) + " -- not enough on its own"
                    if reasons
                    else "no distinct specialties, no fan-out, no independent review"
                ),
            )
        )
    return findings


def render(findings: list[Finding]) -> str:
    return "\n".join(f"[{f.kind:>8}] {f.message}" for f in findings)
