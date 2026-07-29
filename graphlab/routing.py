"""Routing you can trust: deterministic code vs. model judgment on the edges.

An edge is a decision, and the question is who makes it. If a model decides
the route, you get flexibility and instability together: the same state can
take different paths on different runs, which makes debugging miserable.

The clean position (Google's stated design rule for ADK's workflow runtime):
deterministic code should control predictable routing, and models should only
handle the steps that need actual judgment. Route with code wherever the
condition is checkable; spend model calls only where interpretation is
genuinely required.

`StubModelRouter` stands in for "let the model decide". It is intentionally
noisy -- like a sampled LLM at temperature -- so the instability is
observable without any API key.
"""

import random
from typing import Callable

from .state import TypedState


def code_route(predicate: Callable[[TypedState], bool]) -> Callable[[TypedState], bool]:
    """A checkable condition. Same state in, same route out, every run."""
    return predicate


class StubModelRouter:
    """A stand-in for model-decided routing.

    With temperature > 0 the decision is sampled, so identical states can
    route differently across runs -- exactly the debugging hazard the
    code-first rule exists to avoid.
    """

    def __init__(self, temperature: float = 0.7, seed: int | None = None):
        self.temperature = temperature
        self.rng = random.Random(seed)

    def condition(self, state: TypedState) -> bool:
        # the "reasoned" answer: a stable function of the state contents
        stable = len(repr(sorted(state.as_dict().items()))) % 2 == 0
        # ...but sampling noise can override it
        if self.rng.random() < self.temperature:
            return self.rng.random() < 0.5
        return stable
