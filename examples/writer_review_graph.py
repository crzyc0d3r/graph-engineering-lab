#!/usr/bin/env python3
"""The starter graph almost every example uses -- researcher, writer, reviewer.

A researcher gathers material, a writer drafts, and a reviewer judges. If the
review passes, the run ends. If it fails, an edge sends the draft back to the
writer. Three nodes, four edges, and one of those edges forms a loop.

Everything is deterministic (stub models, no API keys) so the mechanics are
observable: the first draft omits a required fact, the evidence-anchored
reviewer catches it, the loop edge sends it back, the second draft passes.

Run: python -m examples.writer_review_graph
"""

from graphlab import END, Graph, Node, TypedState
from graphlab.checkpoints import Checkpointer
from graphlab.review import make_reviewer

CORPUS = {
    "topic": "shared-state graphs",
    "facts": [
        "nodes are units of work",
        "edges decide what runs next",
        "state flows along the edges",
    ],
}

SCHEMA = {
    "facts": list,
    "draft": str,
    "attempts": int,
    "approved": bool,
    "review_note": str,
}

WRITE_ACCESS = {
    "facts": {"researcher"},
    "draft": {"writer"},
    "attempts": {"writer"},
    "approved": {"reviewer"},
    "review_note": {"reviewer"},
}


def researcher_fn(state: TypedState, node: Node) -> None:
    state.write(node.name, "facts", list(CORPUS["facts"]))


def writer_fn(state: TypedState, node: Node) -> None:
    attempt = state.get("attempts", 0) + 1
    state.write(node.name, "attempts", attempt)
    facts = state.read("facts")
    used = facts[:-1] if attempt == 1 else facts  # first draft forgets a fact
    state.write(node.name, "draft", f"On {CORPUS['topic']}: " + "; ".join(used) + ".")


def check_evidence(draft: str, facts: list) -> tuple[bool, str]:
    """Anchored to a checkable artifact: every required fact must appear."""
    missing = [f for f in facts if f not in draft]
    if missing:
        return False, f"missing required facts: {missing}"
    return True, "all required facts present"


def build() -> Graph:
    g = Graph("writer-review")
    g.add_node(Node("researcher", researcher_fn, model="stub-model-a",
                    specialty="gathers material", token_cost=1200))
    g.add_node(Node("writer", writer_fn, model="stub-model-a",
                    specialty="drafts prose", token_cost=2000))
    g.add_node(make_reviewer(
        "reviewer",
        model="stub-model-b",              # a different model than the writer
        fresh_fields=["draft", "facts"],   # fresh context, not the full transcript
        evidence_check=check_evidence,
        notes_field="review_note",
    ))
    g.add_edge("researcher", "writer")
    g.add_edge("reviewer", END, condition=lambda s: s.read("approved"), label="pass")
    g.add_edge("reviewer", "writer", condition=lambda s: not s.read("approved"), label="fail")
    g.add_edge("writer", "reviewer")
    return g


def main() -> None:
    g = build()
    state = TypedState(SCHEMA, WRITE_ACCESS)
    cp = Checkpointer()
    result = g.run(state, max_steps=10, token_budget=20_000, checkpointer=cp)

    print(f"path:   {' -> '.join(result.path)}")
    print(f"status: {result.status} | token spend ~{result.spend}")
    print(f"draft:  {state.read('draft')}")
    print(f"review: {state.read('review_note')}")
    print("\nwrite log:")
    for rec in state.history():
        print(f"  step {rec.step}: {rec.node:>10} wrote {rec.field} = {rec.value_repr}")
    print(f"\ncheckpoints recorded: {len(cp.checkpoints)} (one per completed node)")


if __name__ == "__main__":
    main()
