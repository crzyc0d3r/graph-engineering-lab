"""Checkpoint state between nodes; replay a run to see exactly where it went bad.

Checkpointing between nodes buys two things: an interrupted run resumes from
the last completed node instead of starting over, and a finished-but-wrong
run can be replayed from any point to locate the write that poisoned the
state.

The one caution: nodes after a checkpoint execute again on replay. Any node
with external side effects (sending an email, creating a record) must be safe
to run twice -- the runtime refuses to replay through a node marked
idempotent=False unless you force it.
"""

from dataclasses import dataclass

from .graph import END, Graph, RunResult
from .state import Snapshot, TypedState


@dataclass
class Checkpoint:
    index: int
    node: str
    snapshot: Snapshot


class Checkpointer:
    def __init__(self) -> None:
        self.checkpoints: list[Checkpoint] = []

    def save(self, index: int, node: str, snapshot: Snapshot) -> None:
        self.checkpoints.append(Checkpoint(index, node, snapshot))

    def latest(self) -> Checkpoint:
        if not self.checkpoints:
            raise IndexError("no checkpoints recorded")
        return self.checkpoints[-1]

    def replay(
        self, graph: Graph, from_index: int, force: bool = False, **run_kwargs
    ) -> tuple[TypedState, RunResult]:
        """Restore the state saved after checkpoint `from_index` and continue.

        Every node executed during the replay is checked for idempotency
        unless force=True.
        """
        cp = self.checkpoints[from_index]
        state = cp.snapshot.to_state()
        nxt = graph.next_after(cp.node, state)
        if nxt is None or nxt == END:
            return state, RunResult(path=[], status="completed", spend=0)
        result = graph.run(
            state,
            start=nxt,
            forbid_non_idempotent=not force,
            **run_kwargs,
        )
        return state, result
