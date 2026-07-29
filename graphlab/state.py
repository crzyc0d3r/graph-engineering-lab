"""Typed shared state with explicit write permissions and a full write log.

In a graph, every node reads from and writes to one shared state object.
That is also how graphs rot: an uninformed write in node two becomes a
confident input for node five, and nobody notices until the output is wrong.

The boring, effective defenses implemented here:

- the state has a typed schema (unknown fields and wrong types are rejected
  at write time, not discovered downstream);
- which nodes may write which fields is declared explicitly (a rogue write
  raises immediately, naming the offender);
- every write is logged with the step and node that made it, so a bad value
  can be traced to its origin instead of debated.
"""

import copy
from dataclasses import dataclass


class StateError(Exception):
    """Base class for shared-state violations."""


class UnknownField(StateError):
    pass


class TypeMismatch(StateError):
    pass


class WriteDenied(StateError):
    pass


class MissingValue(StateError):
    pass


@dataclass(frozen=True)
class WriteRecord:
    step: int
    node: str
    field: str
    value_repr: str


class Snapshot:
    """Deep-copied state at a point in time; can be revived into a TypedState."""

    def __init__(self, schema, write_access, data, log, step):
        self.schema = schema
        self.write_access = write_access
        self.data = data
        self.log = log
        self.step = step

    def to_state(self) -> "TypedState":
        st = TypedState(self.schema, self.write_access)
        st._data = copy.deepcopy(self.data)
        st._log = list(self.log)
        st._step = self.step
        return st


class TypedState:
    """Shared state flowing along the edges.

    schema:       field name -> expected type
    write_access: field name -> set of node names allowed to write it.
                  Pass None to run permissive (any node may write any schema
                  field) -- useful for demonstrating exactly why you should
                  not run permissive.
    """

    def __init__(self, schema: dict[str, type], write_access: dict[str, set[str]] | None = None):
        self.schema = dict(schema)
        self.write_access = (
            None if write_access is None else {k: set(v) for k, v in write_access.items()}
        )
        self._data: dict[str, object] = {}
        self._log: list[WriteRecord] = []
        self._step = 0

    # -- runtime bookkeeping ------------------------------------------------
    def set_step(self, step: int) -> None:
        self._step = step

    # -- reads --------------------------------------------------------------
    def read(self, field: str):
        if field not in self.schema:
            raise UnknownField(f"field '{field}' is not in the state schema")
        if field not in self._data:
            raise MissingValue(f"field '{field}' has not been written yet")
        return self._data[field]

    def get(self, field: str, default=None):
        if field not in self.schema:
            raise UnknownField(f"field '{field}' is not in the state schema")
        return self._data.get(field, default)

    # -- writes -------------------------------------------------------------
    def write(self, node: str, field: str, value) -> None:
        if field not in self.schema:
            raise UnknownField(
                f"node '{node}' tried to write unknown field '{field}' "
                f"(schema: {sorted(self.schema)})"
            )
        expected = self.schema[field]
        if not isinstance(value, expected):
            raise TypeMismatch(
                f"node '{node}' wrote {type(value).__name__} to field "
                f"'{field}' (schema says {expected.__name__})"
            )
        if self.write_access is not None:
            allowed = self.write_access.get(field, set())
            if node not in allowed:
                raise WriteDenied(
                    f"node '{node}' may not write field '{field}' "
                    f"(allowed: {sorted(allowed) or 'nobody'})"
                )
        self._data[field] = value
        self._log.append(WriteRecord(self._step, node, field, repr(value)[:120]))

    # -- inspection ---------------------------------------------------------
    def history(self, field: str | None = None) -> list[WriteRecord]:
        if field is None:
            return list(self._log)
        return [r for r in self._log if r.field == field]

    def as_dict(self) -> dict:
        return dict(self._data)

    def snapshot(self) -> Snapshot:
        return Snapshot(
            self.schema,
            self.write_access,
            copy.deepcopy(self._data),
            list(self._log),
            self._step,
        )
