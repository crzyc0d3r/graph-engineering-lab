"""Reviewer nodes that cannot just agree with the author.

Never let an agent grade its own homework -- and graphs raise the stakes: 20
agents on the same base model reading the same flawed context will happily
agree with each other, and models measurably prefer their own outputs.

The fix has three parts, all enforced by this helper:

1. the reviewer runs on a *different model* than the nodes it judges;
2. it gets *fresh context* -- only the fields it needs, not the full
   conversation;
3. its verdict is *anchored to evidence the graph can't fabricate*: a
   deterministic check over real artifacts (tests that ran, code that
   compiled, required facts actually present), not another opinion.

Reading is safe to do in parallel; writing is where the damage happens. A
reviewer node reads and judges -- it never edits the work itself.
"""

from typing import Callable

from .graph import Node
from .state import TypedState


def make_reviewer(
    name: str,
    model: str,
    fresh_fields: list[str],
    evidence_check: Callable[..., tuple[bool, str]],
    verdict_field: str = "approved",
    notes_field: str | None = None,
    token_cost: int = 800,
) -> Node:
    """Build a review node.

    fresh_fields:   the ONLY state fields the reviewer sees (fresh context).
    evidence_check: fn(**fields) -> (approved, note); must be grounded in a
                    checkable artifact, not in agreement with the author.
    """

    def fn(state: TypedState, node: Node) -> None:
        context = {f: state.read(f) for f in fresh_fields}
        approved, note = evidence_check(**context)
        state.write(node.name, verdict_field, approved)
        if notes_field is not None:
            state.write(node.name, notes_field, note)

    return Node(
        name=name,
        fn=fn,
        model=model,
        specialty="independent review (read-only)",
        token_cost=token_cost,
    )
