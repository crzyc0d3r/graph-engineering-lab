#!/usr/bin/env python3
"""How shared state rots -- and how a typed schema with write permissions stops it.

Five-node pipeline: fetch -> parse -> enrich -> summarize -> publish.
The parse node makes an uninformed guess and writes it into a field it has no
business touching ("customer tier"). Four nodes later that guess is a
confident input to the published output, and nothing ever looked wrong.

Run A (permissive state): the bad write sails through; the wrong output ships.
Run B (typed + write access): the same write raises immediately, naming the
offending node and field.
Run C (fixed pipeline + checkpoints): the write log and per-node checkpoints
show exactly which node wrote which field at which step -- and replaying from
a checkpoint refuses to re-run the non-idempotent publish node unless forced.

Run: python -m examples.state_hygiene_demo
"""

from graphlab import Graph, Node, TypedState, WriteDenied
from graphlab.checkpoints import Checkpointer
from graphlab.graph import ReplaySideEffectError

SCHEMA = {
    "raw": str,
    "records": list,
    "tier": str,
    "summary": str,
    "published": str,
}

WRITE_ACCESS = {
    "raw": {"fetch"},
    "records": {"parse"},
    "tier": {"enrich"},      # enrich owns this field; nobody else
    "summary": {"summarize"},
    "published": {"publish"},
}


def fetch_fn(state, node):
    state.write(node.name, "raw", "acct=1442 spend=310 region=eu")


def parse_fn_rogue(state, node):
    state.write(node.name, "records", [{"acct": 1442, "spend": 310, "region": "eu"}])
    # the uninformed write: parse has no tier data, it is guessing
    state.write(node.name, "tier", "platinum")


def parse_fn_fixed(state, node):
    state.write(node.name, "records", [{"acct": 1442, "spend": 310, "region": "eu"}])


def enrich_fn(state, node):
    # the rightful owner: computes tier from actual spend
    if state.get("tier") is None:
        spend = state.read("records")[0]["spend"]
        state.write(node.name, "tier", "gold" if spend >= 300 else "standard")
    # if a value is already there, enrich (reasonably) trusts it -- that is
    # exactly how an uninformed write becomes a confident input downstream


def summarize_fn(state, node):
    rec = state.read("records")[0]
    state.write(node.name, "summary", f"account {rec['acct']}: {state.read('tier')} tier")


def publish_fn(state, node):
    state.write(node.name, "published", f"SENT: {state.read('summary')}")


def build(parse_fn) -> Graph:
    g = Graph("reporting-pipeline")
    g.add_node(Node("fetch", fetch_fn, specialty="io"))
    g.add_node(Node("parse", parse_fn, model="stub-model-a", specialty="structuring"))
    g.add_node(Node("enrich", enrich_fn, specialty="business rules"))
    g.add_node(Node("summarize", summarize_fn, model="stub-model-a", specialty="prose"))
    g.add_node(Node("publish", publish_fn, specialty="delivery", idempotent=False))
    for a, b in [("fetch", "parse"), ("parse", "enrich"), ("enrich", "summarize"),
                 ("summarize", "publish")]:
        g.add_edge(a, b)
    return g


def main() -> None:
    print("== run A: permissive shared state ==")
    state_a = TypedState(SCHEMA, write_access=None)  # anyone may write anything
    build(parse_fn_rogue).run(state_a)
    print(f"published: {state_a.read('published')!r}")
    print("(wrong tier shipped; 'platinum' was a guess made by parse at step 1)")
    origin = state_a.history("tier")[0]
    print(f"forensics after the fact: tier first written by "
          f"'{origin.node}' at step {origin.step}\n")

    print("== run B: typed schema + explicit write access ==")
    state_b = TypedState(SCHEMA, WRITE_ACCESS)
    try:
        build(parse_fn_rogue).run(state_b)
    except WriteDenied as e:
        print(f"caught at write time: {e}\n")

    print("== run C: fixed pipeline, checkpoints, replay safety ==")
    state_c = TypedState(SCHEMA, WRITE_ACCESS)
    cp = Checkpointer()
    result = build(parse_fn_fixed).run(state_c, checkpointer=cp)
    print(f"path: {' -> '.join(result.path)}")
    print(f"published: {state_c.read('published')!r}")
    print("write log:")
    for rec in state_c.history():
        print(f"  step {rec.step}: {rec.node:>9} wrote {rec.field}")
    print("replaying from the checkpoint after 'enrich'...")
    try:
        cp.replay(build(parse_fn_fixed), from_index=2)
    except ReplaySideEffectError as e:
        print(f"refused: {e}")
    _, replay_result = cp.replay(build(parse_fn_fixed), from_index=2, force=True)
    print(f"forced replay re-ran: {' -> '.join(replay_result.path)} "
          "(safe here, but the runtime made us say so)")


if __name__ == "__main__":
    main()
