# graph-engineering-lab

A minimal, dependency-free graph runtime for coordinating agent loops — plus
an auditor that tells you when your graph shouldn't exist. Every demo runs
offline with deterministic stub models, so the coordination mechanics are
observable without an API key.

## Why

The moment you have several agent loops that need to work together, you have
a coordination problem, and graphs are how engineers have always described
coordination. A graph is three things: **nodes** are units of work (an agent,
a model call, a deterministic function, a tool, a human approval), **edges**
decide what runs next (in sequence or conditionally), and **state** is a
shared object flowing along the edges. A single agent loop is just a one-node
graph with an edge pointing back to itself — graphs don't replace loops, they
connect and govern them.

Frameworks have shipped this model for years (LangGraph's nodes-and-edges
over shared state, AutoGen's GraphFlow, the workflow runtime in Google's
ADK). The discipline isn't inventing graphs — it's knowing when to use one
and how to keep it from rotting. That has four hard problems, and each one is
a working artifact in this repo:

1. **Knowing when a node deserves to exist.** A node earns its place only if
   it represents a real specialty — a different model, a different toolset,
   or a genuinely separate role like a read-only reviewer. The auditor
   (`graphlab/audit.py`) applies the napkin test, flags collapse candidates,
   and estimates token economics (a single agent burns roughly 4× the tokens
   of a chat interaction; multi-agent systems roughly 15×).
2. **Keeping shared state clean.** An uninformed write in node two becomes a
   confident input for node five. `graphlab/state.py` gives the state a typed
   schema, explicit per-field write permissions, and a full write log;
   `graphlab/checkpoints.py` snapshots state between nodes so a run can be
   replayed to see exactly where it went bad — refusing to re-execute
   non-idempotent nodes, because nodes after a checkpoint run again.
3. **Routing you can trust.** An edge is a decision, and the question is who
   makes it. `graphlab/routing.py` contrasts checkable code predicates with a
   stub "model-decided" router whose sampled decisions send identical states
   down different paths on different runs.
4. **Agents agreeing with each other.** Models measurably prefer their own
   outputs, so a reviewer must be a different model, given fresh context, and
   anchored to evidence the graph can't fabricate. `graphlab/review.py`
   builds read-only reviewer nodes with exactly those constraints.

## Code map

| File | Responsibility |
|---|---|
| `graphlab/state.py` | `TypedState`: schema-validated, permission-checked shared state with a per-write audit log and deep-copy snapshots |
| `graphlab/graph.py` | `Node`, `Edge`, `Graph.run()`: conditional routing, loop brakes (`max_steps`), per-run token budgets, replay-safety guard |
| `graphlab/checkpoints.py` | `Checkpointer`: snapshot after every node; `replay()` restores a snapshot and continues, refusing non-idempotent re-execution unless forced |
| `graphlab/routing.py` | `code_route` (deterministic predicates) vs `StubModelRouter` (sampled decisions, the debugging hazard) |
| `graphlab/review.py` | `make_reviewer()`: different-model, fresh-context, evidence-anchored, read-only review nodes |
| `graphlab/audit.py` | Napkin test, collapse candidates, token-cost estimate, and the reach-for-a-graph decision rule |
| `examples/writer_review_graph.py` | The starter graph: researcher → writer → reviewer with a fail loop back to the writer |
| `examples/state_hygiene_demo.py` | The rogue-write incident, three ways: permissive state ships it, typed state catches it, checkpoints locate it |
| `examples/routing_demo.py` | Six runs code-routed vs six runs model-routed on identical input |
| `examples/overkill_demo.py` | "Summarize a PDF" as a five-node graph, taken apart by the auditor |
| `tests/test_graphlab.py` | Unit tests for all of the above |

How the pieces fit: examples build `Graph`s out of `Node`s and edges; `run()`
drives node functions over one `TypedState`, saving a checkpoint after each
node; the auditor never executes anything — it judges structure alone.

```mermaid
flowchart TD
    subgraph example["writer-review graph (examples/)"]
        R[researcher<br/>stub-model-a] --> W[writer<br/>stub-model-a]
        W --> V{reviewer<br/>stub-model-b, fresh context,<br/>evidence-anchored}
        V -- pass --> E((END))
        V -- fail --> W
    end
    subgraph runtime["graphlab runtime"]
        G[graph.py<br/>routing, brakes, budgets] --> S[(state.py<br/>typed, permissioned,<br/>write-logged)]
        G --> C[checkpoints.py<br/>snapshot / replay guard]
    end
    subgraph judge["static analysis"]
        A[audit.py<br/>napkin test, collapse,<br/>cost, verdict]
    end
    example -. executed by .-> runtime
    example -. structure judged by .-> judge
```

## Run it

```bash
python -m examples.writer_review_graph   # the loop: draft fails review, gets sent back, passes
python -m examples.state_hygiene_demo    # rogue write shipped / caught / traced
python -m examples.routing_demo          # route stability: code vs model
python -m examples.overkill_demo         # the auditor dismantles a 5-node line
python -m pytest tests/ -q               # or: python -m unittest discover tests
```

No dependencies beyond the Python 3.10+ standard library.

## The decision rule

Reach for a graph when the work splits into genuine specialties, needs
parallel fan-out and join, needs different models per step, or needs failure
isolation and auditable routing. Otherwise, stay in the loop — a graph of
weak loops is just a distributed failure. Build up to it: master a single
loop first, draw the graph on paper before writing code, define the state
schema and write access up front, make the reviewer a different model
anchored to external evidence, and put budget caps on every node.

## References

- [LangGraph](https://github.com/langchain-ai/langgraph) — nodes and edges over shared state, and the source of the honest advice that a straightforward tool loop doesn't need it
- [AutoGen](https://github.com/microsoft/autogen) — GraphFlow workflows
- [Google ADK](https://github.com/google/adk-python) — the deterministic-routing design stance
- [Anthropic, Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — find the simplest solution possible; token-multiplier figures for single vs multi-agent systems
