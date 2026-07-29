"""A minimal graph runtime: nodes, edges, shared state, brakes, and budgets.

A graph is three things: nodes are units of work (an agent, a model call, a
deterministic function, a tool, a human approval); edges decide what runs
next (in sequence or conditionally, based on what the last node produced);
and state is the shared object flowing along the edges.

A single agent loop is just a one-node graph with an edge pointing back to
itself -- graphs don't replace loops, they connect and govern them. The
governing parts here are the ones production graphs need:

- max_steps: a hard brake, because loops in graphs (reviewer sends work back
  to the writer) must not run forever;
- token_budget: a spending cap, because a graph is many loops spending
  tokens in parallel and a weak verifier burns money concurrently;
- forbid_non_idempotent: replay safety -- nodes after a checkpoint execute
  again, so any node with external side effects must either be safe to run
  twice or be explicitly forced.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from .state import TypedState

END = "__end__"


class ReplaySideEffectError(RuntimeError):
    """Raised when a replay would re-execute a node with external side effects."""


@dataclass
class Node:
    name: str
    fn: Callable[[TypedState, "Node"], None]
    model: str = "code"      # "code" = deterministic function, otherwise a model id
    specialty: str = ""      # the real specialty that justifies this node's existence
    idempotent: bool = True  # safe to execute twice (replays re-run nodes)
    token_cost: int = 0      # rough tokens per execution; 0 for pure code


@dataclass
class Edge:
    src: str
    dst: str
    condition: Optional[Callable[[TypedState], bool]] = None  # None = unconditional
    label: str = ""


@dataclass
class RunResult:
    path: list[str] = field(default_factory=list)
    status: str = "completed"  # completed | max_steps | budget_exhausted
    spend: int = 0


class Graph:
    def __init__(self, name: str):
        self.name = name
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.entry: str | None = None

    # -- construction -------------------------------------------------------
    def add_node(self, node: Node) -> Node:
        if node.name in self.nodes:
            raise ValueError(f"duplicate node '{node.name}'")
        self.nodes[node.name] = node
        if self.entry is None:
            self.entry = node.name
        return node

    def add_edge(
        self,
        src: str,
        dst: str,
        condition: Optional[Callable[[TypedState], bool]] = None,
        label: str = "",
    ) -> None:
        for end in (src, dst):
            if end not in self.nodes and end != END:
                raise ValueError(f"edge references unknown node '{end}'")
        self.edges.append(Edge(src, dst, condition, label))

    def set_entry(self, name: str) -> None:
        if name not in self.nodes:
            raise ValueError(f"unknown entry node '{name}'")
        self.entry = name

    # -- topology helpers (used by the auditor too) -------------------------
    def out_edges(self, name: str) -> list[Edge]:
        return [e for e in self.edges if e.src == name]

    def in_edges(self, name: str) -> list[Edge]:
        return [e for e in self.edges if e.dst == name]

    def next_after(self, current: str, state: TypedState) -> str | None:
        """An edge is a decision; this evaluates who runs next.

        Conditional edges are evaluated in declaration order; the first whose
        condition holds wins. If none holds, the first unconditional edge is
        taken. No edge -> the run ends.
        """
        unconditional = None
        for e in self.out_edges(current):
            if e.condition is None:
                if unconditional is None:
                    unconditional = e.dst
            elif e.condition(state):
                return e.dst
        return unconditional

    # -- execution ----------------------------------------------------------
    def run(
        self,
        state: TypedState,
        start: str | None = None,
        max_steps: int = 25,
        token_budget: int | None = None,
        checkpointer=None,
        forbid_non_idempotent: bool = False,
    ) -> RunResult:
        current = start or self.entry
        if current is None:
            raise ValueError("graph has no entry node")
        result = RunResult()
        while current is not None and current != END:
            if len(result.path) >= max_steps:
                result.status = "max_steps"
                return result
            node = self.nodes[current]
            if forbid_non_idempotent and not node.idempotent:
                raise ReplaySideEffectError(
                    f"replay would re-execute non-idempotent node '{node.name}' "
                    "(external side effects are not safe to run twice); "
                    "pass force=True only if you have verified it is safe"
                )
            state.set_step(len(result.path))
            node.fn(state, node)
            result.path.append(current)
            result.spend += node.token_cost
            if checkpointer is not None:
                checkpointer.save(len(result.path) - 1, current, state.snapshot())
            if token_budget is not None and result.spend > token_budget:
                result.status = "budget_exhausted"
                return result
            current = self.next_after(current, state)
        result.status = "completed"
        return result
