"""Unit tests for the graph runtime, state hygiene, checkpoints, and auditor."""

import unittest

from graphlab import END, Graph, Node, TypedState
from graphlab.audit import audit, collapse_candidates, graph_is_justified
from graphlab.checkpoints import Checkpointer
from graphlab.graph import ReplaySideEffectError
from graphlab.routing import StubModelRouter, code_route
from graphlab.state import MissingValue, TypeMismatch, UnknownField, WriteDenied


def _noop(state, node):
    pass


class TestState(unittest.TestCase):
    def setUp(self):
        self.state = TypedState({"x": int, "y": str}, {"x": {"a"}, "y": {"b"}})

    def test_write_and_read(self):
        self.state.write("a", "x", 5)
        self.assertEqual(self.state.read("x"), 5)

    def test_write_denied(self):
        with self.assertRaises(WriteDenied):
            self.state.write("b", "x", 5)

    def test_type_mismatch(self):
        with self.assertRaises(TypeMismatch):
            self.state.write("a", "x", "not an int")

    def test_unknown_field(self):
        with self.assertRaises(UnknownField):
            self.state.write("a", "z", 1)
        with self.assertRaises(UnknownField):
            self.state.read("z")

    def test_missing_value(self):
        with self.assertRaises(MissingValue):
            self.state.read("x")
        self.assertIsNone(self.state.get("x"))

    def test_history_traces_writer(self):
        self.state.write("a", "x", 1)
        self.state.write("b", "y", "hi")
        recs = self.state.history("x")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].node, "a")

    def test_permissive_mode_allows_any_writer(self):
        st = TypedState({"x": int}, write_access=None)
        st.write("anyone", "x", 3)
        self.assertEqual(st.read("x"), 3)


class TestGraph(unittest.TestCase):
    def _loop_graph(self, token_cost=0):
        g = Graph("loop")
        g.add_node(Node("a", _noop, model="m", token_cost=token_cost))
        g.add_edge("a", "a")
        return g

    def test_max_steps_brake(self):
        g = self._loop_graph()
        result = g.run(TypedState({}), max_steps=5)
        self.assertEqual(result.status, "max_steps")
        self.assertEqual(result.path, ["a"] * 5)

    def test_token_budget_stops_the_run(self):
        g = self._loop_graph(token_cost=1000)
        result = g.run(TypedState({}), max_steps=100, token_budget=2500)
        self.assertEqual(result.status, "budget_exhausted")
        self.assertEqual(result.spend, 3000)

    def test_conditional_routing(self):
        g = Graph("route")
        g.add_node(Node("start", lambda s, n: s.write(n.name, "v", 7)))
        g.add_node(Node("hi", _noop))
        g.add_node(Node("lo", _noop))
        g.add_edge("start", "hi", condition=lambda s: s.read("v") > 5)
        g.add_edge("start", "lo")
        g.add_edge("hi", END)
        g.add_edge("lo", END)
        result = g.run(TypedState({"v": int}))
        self.assertEqual(result.path, ["start", "hi"])
        self.assertEqual(result.status, "completed")


class TestCheckpoints(unittest.TestCase):
    def _pipeline(self):
        g = Graph("p")
        g.add_node(Node("one", lambda s, n: s.write(n.name, "a", 1)))
        g.add_node(Node("two", lambda s, n: s.write(n.name, "b", 2)))
        g.add_node(Node("send", lambda s, n: s.write(n.name, "c", 3), idempotent=False))
        g.add_edge("one", "two")
        g.add_edge("two", "send")
        return g

    def test_checkpoints_recorded_per_node(self):
        g = self._pipeline()
        cp = Checkpointer()
        state = TypedState({"a": int, "b": int, "c": int})
        g.run(state, checkpointer=cp)
        self.assertEqual([c.node for c in cp.checkpoints], ["one", "two", "send"])

    def test_replay_resumes_from_snapshot(self):
        g = self._pipeline()
        cp = Checkpointer()
        g.run(TypedState({"a": int, "b": int, "c": int}), checkpointer=cp)
        state, result = cp.replay(g, from_index=1, force=True)
        self.assertEqual(result.path, ["send"])
        self.assertEqual(state.read("a"), 1)
        self.assertEqual(state.read("c"), 3)

    def test_replay_refuses_non_idempotent_nodes(self):
        g = self._pipeline()
        cp = Checkpointer()
        g.run(TypedState({"a": int, "b": int, "c": int}), checkpointer=cp)
        with self.assertRaises(ReplaySideEffectError):
            cp.replay(g, from_index=1)

    def test_replay_from_final_checkpoint_is_a_noop(self):
        g = self._pipeline()
        cp = Checkpointer()
        g.run(TypedState({"a": int, "b": int, "c": int}), checkpointer=cp)
        _, result = cp.replay(g, from_index=2)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.path, [])


class TestRouting(unittest.TestCase):
    def test_code_route_is_deterministic(self):
        st = TypedState({"x": int}, write_access=None)
        st.write("n", "x", 9)
        pred = code_route(lambda s: s.read("x") > 5)
        self.assertTrue(all(pred(st) for _ in range(10)))

    def test_model_router_is_not(self):
        router = StubModelRouter(temperature=1.0, seed=3)
        st = TypedState({"x": int}, write_access=None)
        st.write("n", "x", 9)
        outcomes = {router.condition(st) for _ in range(20)}
        self.assertEqual(outcomes, {True, False})


class TestAudit(unittest.TestCase):
    def _linear_same_model(self, n=5):
        g = Graph("linear")
        names = [f"n{i}" for i in range(n)]
        for name in names:
            g.add_node(Node(name, _noop, model="m", token_cost=500))
        for a, b in zip(names, names[1:]):
            g.add_edge(a, b)
        g.add_edge(names[-1], END)
        return g

    def test_collapse_candidates_found_in_linear_chain(self):
        g = self._linear_same_model()
        pairs = collapse_candidates(g)
        self.assertGreaterEqual(len(pairs), 3)

    def test_linear_single_model_graph_is_not_justified(self):
        justified, _ = graph_is_justified(self._linear_same_model())
        self.assertFalse(justified)
        kinds = {f.kind for f in audit(self._linear_same_model())}
        self.assertIn("collapse", kinds)
        self.assertIn("verdict", kinds)

    def test_napkin_test_fails_for_sprawl(self):
        g = self._linear_same_model(8)
        self.assertTrue(any(f.kind == "napkin" for f in audit(g)))

    def test_multi_model_reviewed_graph_is_justified(self):
        g = Graph("justified")
        g.add_node(Node("worker", _noop, model="model-a", specialty="drafting"))
        g.add_node(Node("reviewer", _noop, model="model-b",
                        specialty="independent review"))
        g.add_edge("worker", "reviewer")
        g.add_edge("reviewer", END, condition=lambda s: True)
        g.add_edge("reviewer", "worker")
        justified, reasons = graph_is_justified(g)
        self.assertTrue(justified)
        self.assertGreaterEqual(len(reasons), 2)


if __name__ == "__main__":
    unittest.main()
