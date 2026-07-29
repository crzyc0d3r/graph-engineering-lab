#!/usr/bin/env python3
"""An edge is a decision -- who makes it?

The same triage graph is wired twice. In the code-routed variant, the
escalation condition is a checkable predicate (severity >= 3). In the
model-routed variant, a stub model "decides" -- sampled, like an LLM at
temperature. Six runs each, identical input state every time.

Code routing: six identical paths. Model routing: the same ticket takes
different paths on different runs, which is what makes debugging miserable.
Route with code wherever the condition is checkable; spend model judgment
only where interpretation is genuinely required.

Run: python -m examples.routing_demo
"""

from graphlab import END, Graph, Node, TypedState
from graphlab.routing import StubModelRouter, code_route

SCHEMA = {"ticket": str, "severity": int, "handled_by": str}
ACCESS = {"ticket": {"intake"}, "severity": {"intake"},
          "handled_by": {"fast_path", "escalate"}}


def intake_fn(state, node):
    state.write(node.name, "ticket", "checkout page returns HTTP 500")
    state.write(node.name, "severity", 4)


def fast_path_fn(state, node):
    state.write(node.name, "handled_by", "fast_path")


def escalate_fn(state, node):
    state.write(node.name, "handled_by", "escalate")


def build(escalate_condition) -> Graph:
    g = Graph("triage")
    g.add_node(Node("intake", intake_fn, specialty="io"))
    g.add_node(Node("fast_path", fast_path_fn, model="stub-model-a", specialty="canned replies"))
    g.add_node(Node("escalate", escalate_fn, model="stub-model-b", specialty="incident handling"))
    g.add_edge("intake", "escalate", condition=escalate_condition, label="needs judgment?")
    g.add_edge("intake", "fast_path")
    g.add_edge("fast_path", END)
    g.add_edge("escalate", END)
    return g


def run_six(name: str, make_condition) -> None:
    print(f"== {name} ==")
    paths = []
    for i in range(6):
        g = build(make_condition())
        state = TypedState(SCHEMA, ACCESS)
        result = g.run(state)
        paths.append(" -> ".join(result.path))
        print(f"  run {i + 1}: {paths[-1]}")
    stable = len(set(paths)) == 1
    print(f"  route stability: {'STABLE' if stable else 'UNSTABLE'} "
          f"({len(set(paths))} distinct path(s))\n")


def main() -> None:
    # deterministic: the condition is a checkable predicate over state
    run_six("code-routed edge (severity >= 3)",
            lambda: code_route(lambda s: s.read("severity") >= 3))

    # model-decided: one shared router sampling at temperature, like an LLM
    router = StubModelRouter(temperature=1.0, seed=11)
    run_six("model-routed edge (stub model at temperature)",
            lambda: router.condition)


if __name__ == "__main__":
    main()
