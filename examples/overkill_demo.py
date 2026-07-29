#!/usr/bin/env python3
"""When the graph is overkill -- which is most of the time.

The classic failure: "summarize this document" built as a five-node graph
with a fetcher, a chunker, a summarizer, a reviewer, and a formatter -- all
running on the same model, in a straight line, with no branching. The
auditor takes it apart: collapse candidates everywhere, multi-agent token
economics for a single-loop job, and a verdict of "stay in the loop".

For contrast, the writer-review graph (different models per step, a loop
edge, an evidence-anchored reviewer) passes the same audit.

Run: python -m examples.overkill_demo
"""

from graphlab import END, Graph, Node, TypedState
from graphlab.audit import audit, render

SCHEMA = {"doc": str, "chunks": list, "summary": str, "approved": bool, "output": str}


def _writes(field, value):
    def fn(state, node):
        state.write(node.name, field, value)
    return fn


def build_overkill() -> Graph:
    g = Graph("summarize-a-pdf, the wrong way")
    g.add_node(Node("fetcher", _writes("doc", "the document"),
                    model="stub-model-a", specialty="", token_cost=900))
    g.add_node(Node("chunker", _writes("chunks", ["the", "document"]),
                    model="stub-model-a", specialty="", token_cost=900))
    g.add_node(Node("summarizer", _writes("summary", "a summary"),
                    model="stub-model-a", specialty="", token_cost=2000))
    g.add_node(Node("checker", _writes("approved", True),
                    model="stub-model-a", specialty="", token_cost=900))
    g.add_node(Node("formatter", _writes("output", "A SUMMARY"),
                    model="stub-model-a", specialty="", token_cost=900))
    for a, b in [("fetcher", "chunker"), ("chunker", "summarizer"),
                 ("summarizer", "checker"), ("checker", "formatter")]:
        g.add_edge(a, b)
    g.add_edge("formatter", END)
    # nobody may write anything twice; it's a straight line on one model
    return g


def main() -> None:
    g = build_overkill()
    state = TypedState(SCHEMA)  # permissive: this demo is about structure
    result = g.run(state)
    print(f"the graph runs fine -- that's the trap. path: {' -> '.join(result.path)}")
    print(f"token spend ~{result.spend} for what one loop could do\n")
    print("auditor findings:")
    print(render(audit(g)))
    print()

    from examples.writer_review_graph import build as build_writer_review
    print("same audit, writer-review graph (different models, loop edge, "
          "evidence-anchored reviewer):")
    print(render(audit(build_writer_review())))


if __name__ == "__main__":
    main()
