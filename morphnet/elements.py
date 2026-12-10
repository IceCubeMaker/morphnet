"""Core string-rewriting elements used by MorphNet networks."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "Node",
    "Delegator",
    "Splitter",
    "IOConnector",
    "Merger",
    "ModelNode",
    "Element",
    "Branch",
    "element_from_dict",
    "walk_elements",
]

MAX_NODE_SIZE = 400  # recursion/bounding cap for nested model-node sizes

Element = Union["Node", "Delegator", "Splitter", "IOConnector", "Merger", "ModelNode"]
Branch = Union["Node", "Delegator", "ModelNode"]


def _substitute_zero(value: str, whole: str) -> str:
    return value.replace("$0", whole)


def _clamp(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))


@dataclass(slots=True)
class Node:
    """if a then b else c"""

    a: str
    b: str
    c: str

    def apply(self, s: str) -> str:
        if self.a == "" or self.a in s:
            return _substitute_zero(self.b, s)
        return _substitute_zero(self.c, s)

    def describe(self) -> str:
        return f"if {self.a!r} in s then {self.b!r} else {self.c!r}"

    def size(self, depth: int = 0) -> int:
        return 1

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "node", "a": self.a, "b": self.b, "c": self.c}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Node":
        return cls(a=d["a"], b=d["b"], c=d["c"])


@dataclass(slots=True)
class Delegator:
    """if a then node b else node c"""

    a: str
    then_branch: Branch
    else_branch: Branch

    def apply(self, s: str) -> str:
        return self.branch_for(s).apply(s)

    def branch_for(self, s: str) -> Branch:
        return self.then_branch if (self.a == "" or self.a in s) else self.else_branch

    def chosen(self, s: str) -> tuple[str, str]:
        branch = self.branch_for(s)
        label = "then" if branch is self.then_branch else "else"
        return label, branch.describe()

    def describe(self) -> str:
        then_d = self.then_branch.describe()
        else_d = self.else_branch.describe()
        text = f"if {self.a!r} in s then ({then_d}) else ({else_d})"
        if len(text) > 80:
            text = text[:77] + "..."
        return text

    def size(self, depth: int = 0) -> int:
        if depth > MAX_WALK_DEPTH:
            return 1
        return 1 + self.then_branch.size(depth + 1) + self.else_branch.size(depth + 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "delegator",
            "a": self.a,
            "then_branch": self.then_branch.to_dict(),
            "else_branch": self.else_branch.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Delegator":
        return cls(
            a=d["a"],
            then_branch=element_from_dict(d["then_branch"]),
            else_branch=element_from_dict(d["else_branch"]),
        )


@dataclass(slots=True)
class Splitter:
    """Splits a string at fraction frac."""

    frac: float

    def split(self, s: str) -> tuple[str, str]:
        k = _clamp(round(self.frac * len(s)), 0, len(s))
        return s[:k], s[k:]

    def describe(self) -> str:
        return f"split at frac={self.frac}"

    def size(self, depth: int = 0) -> int:
        return 1

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "splitter", "frac": self.frac}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Splitter":
        return cls(frac=float(d["frac"]))


@dataclass(slots=True)
class IOConnector:
    """Connects an input slot to an output slot when both are non-empty."""

    in_slot: str
    out_slot: str

    def connect(self, pieces: dict[str, str]) -> tuple[str, str] | None:
        a = pieces[self.in_slot]
        b = pieces[self.out_slot]
        if a and b:
            return (a, b)
        return None

    def describe(self) -> str:
        return f"connect {self.in_slot}\u2192{self.out_slot}"

    def size(self, depth: int = 0) -> int:
        return 1

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "io_connector", "in_slot": self.in_slot, "out_slot": self.out_slot}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IOConnector":
        return cls(in_slot=d["in_slot"], out_slot=d["out_slot"])


@dataclass(slots=True)
class Merger:
    """Merges the output-sides of bonds according to mode."""

    mode: str
    sep: str
    fallback_slot: str = "il"

    def merge(self, bonds: list[tuple[str, str]], pieces: dict[str, str]) -> str:
        bs = [b for (_, b) in bonds]
        if not bs:
            return pieces.get(self.fallback_slot, "")
        if self.mode == "concat_b":
            return self.sep.join(bs)
        if self.mode == "interleave":
            chars: list[str] = []
            max_len = max(len(b) for b in bs)
            for i in range(max_len):
                for b in bs:
                    if i < len(b):
                        chars.append(b[i])
            return self.sep.join(chars)
        if self.mode == "take_first":
            return bs[0]
        if self.mode == "take_longest":
            longest = bs[0]
            for b in bs[1:]:
                if len(b) > len(longest):
                    longest = b
            return longest
        raise ValueError(f"Unknown merger mode: {self.mode}")

    def describe(self) -> str:
        return f"merge ({self.mode}, sep={self.sep!r}, fallback={self.fallback_slot})"

    def size(self, depth: int = 0) -> int:
        return 1

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "merger", "mode": self.mode, "sep": self.sep, "fallback_slot": self.fallback_slot}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Merger":
        return cls(mode=d["mode"], sep=d["sep"], fallback_slot=d.get("fallback_slot", "il"))


@dataclass(slots=True)
class ModelNode:
    """A reusable champion sub-network: one saved model per problem.

    The node stores a serialized Network plus metadata.  ``apply`` rebuilds and
    caches the network, then runs its ``core_apply`` ``max(1, loops)`` times.
    ``size`` counts the full stored network including any nested ModelNodes,
    capped at MAX_NODE_SIZE so speed scoring stays honest even for deep nests.
    """

    problem_id: str
    loops: int
    accuracy: float
    cost: int
    network: dict
    members: tuple[str, ...] = ()
    _core: object = field(default=None, repr=False, compare=False)

    def apply(self, s: str) -> str:
        if self._core is None:
            from morphnet.model import Network

            self._core = Network.from_dict(self.network)
        loops = max(1, self.loops)
        for _ in range(loops):
            s = self._core.core_apply(s)
        return s

    def describe(self) -> str:
        return f"model {self.problem_id} (loops={self.loops}, acc={self.accuracy:.3f})"

    def size(self, depth: int = 0) -> int:
        if depth > MAX_WALK_DEPTH:
            return 1
        if self._core is None:
            from morphnet.model import Network

            self._core = Network.from_dict(self.network)
        # Recursive size keeps sub-nodes accountable; cap keeps scoring honest.
        count = self._core.element_count(depth + 1)
        return min(1 + count, MAX_NODE_SIZE)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": "model_node",
            "problem_id": self.problem_id,
            "loops": self.loops,
            "accuracy": self.accuracy,
            "cost": self.cost,
            "network": self.network,
        }
        if self.members:
            d["members"] = list(self.members)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelNode":
        members = d.get("members", [])
        return cls(
            problem_id=d["problem_id"],
            loops=int(d["loops"]),
            accuracy=float(d["accuracy"]),
            cost=int(d["cost"]),
            network=d["network"],
            members=tuple(members) if members else (),
        )


def element_from_dict(d: dict[str, Any]) -> Element:
    kind = d.get("kind")
    if kind == "node":
        return Node.from_dict(d)
    if kind == "delegator":
        return Delegator.from_dict(d)
    if kind == "splitter":
        return Splitter.from_dict(d)
    if kind == "io_connector":
        return IOConnector.from_dict(d)
    if kind == "merger":
        return Merger.from_dict(d)
    if kind == "model_node":
        return ModelNode.from_dict(d)
    raise ValueError(f"Unknown element kind: {kind}")


MAX_WALK_DEPTH = 8


def walk_elements(network_or_element) -> Iterator[Element]:
    """Recursively yield every element inside a network or element.

    Descends into dataclass fields that hold elements or lists of elements.
    For a ``ModelNode`` it also walks the stored network (using the cached
    ``_core`` when available).  Recursion is bounded by ``MAX_WALK_DEPTH`` and
    by remembering visited ``id()`` values so self-similar structures terminate.
    """
    from morphnet.model import Network

    visited: set[int] = set()

    def _walk(obj: Any, depth: int) -> Iterator[Element]:
        if depth > MAX_WALK_DEPTH:
            return
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)
        if isinstance(obj, ModelNode):
            yield obj
            core = obj._core
            if core is None:
                core = Network.from_dict(obj.network)
                obj._core = core
            yield from _walk(core, depth + 1)
            return
        if isinstance(obj, Network):
            for field_name in (
                "split_in",
                "split_out",
                "connectors",
                "merger",
                "delegators",
                "head",
            ):
                yield from _walk(getattr(obj, field_name), depth + 1)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                yield from _walk(item, depth + 1)
            return
        if isinstance(obj, (Node, Delegator, Splitter, IOConnector, Merger)):
            yield obj
            if isinstance(obj, Delegator):
                yield from _walk(obj.then_branch, depth + 1)
                yield from _walk(obj.else_branch, depth + 1)

    return _walk(network_or_element, 0)
