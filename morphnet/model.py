"""Network model and SolveResult definition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from morphnet.elements import (
    MAX_NODE_SIZE,
    Branch,
    Delegator,
    Element,
    IOConnector,
    Merger,
    Splitter,
    element_from_dict,
)

__all__ = ["Network", "SolveResult", "SolveStep"]


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Result of running a network on one problem."""

    output: str
    iterations: int
    cost: int


@dataclass(frozen=True, slots=True)
class SolveStep:
    """One observable step inside ``Network.solve``."""

    iteration: int
    stage: str
    index: int
    rule: str
    before: str
    after: str
    changed: bool
    detail: str = ""


@dataclass(slots=True)
class Network:
    """A complete string-rewriting network."""

    name: str
    split_in: Splitter
    split_out: Splitter
    connectors: list[IOConnector]
    merger: Merger
    delegators: list[Element]
    head: Branch
    max_iters: int

    def solve(
        self,
        problem_input: str,
        target: str | None = None,
        observer: "Callable[[str, str], None] | None" = None,
        trace: list[SolveStep] | None = None,
    ) -> SolveResult:
        max_iters = max(0, self.max_iters)
        x = problem_input
        y = ""
        out = ""
        cost = 0
        it = 0
        tracing = trace is not None
        for it in range(max_iters + 1):
            il, ir = self.split_in.split(x)
            cost += 1
            if tracing:
                trace.append(
                    SolveStep(
                        iteration=it + 1,
                        stage="split_in",
                        index=0,
                        rule=self.split_in.describe(),
                        before=x,
                        after=f"{il}|{ir}",
                        changed=(x != f"{il}|{ir}"),
                        detail=f"cut at {len(il)}",
                    )
                )
            ol, or_ = self.split_out.split(y)
            cost += 1
            if tracing:
                trace.append(
                    SolveStep(
                        iteration=it + 1,
                        stage="split_out",
                        index=0,
                        rule=self.split_out.describe(),
                        before=y,
                        after=f"{ol}|{or_}",
                        changed=(y != f"{ol}|{or_}"),
                        detail=f"cut at {len(ol)}",
                    )
                )
            pieces = {"il": il, "ir": ir, "ol": ol, "or": or_}
            bonds: list[tuple[str, str]] = []
            for idx, c in enumerate(self.connectors):
                cost += 1
                b = c.connect(pieces)
                if tracing:
                    if b:
                        detail = f"bond '{b[0]}'\u2192'{b[1]}' accepted"
                        after = f"{b[0]}|{b[1]}"
                    else:
                        detail = "skipped (missing side)"
                        after = f"{pieces[c.in_slot]}|{pieces[c.out_slot]}"
                    trace.append(
                        SolveStep(
                            iteration=it + 1,
                            stage="io",
                            index=idx,
                            rule=c.describe(),
                            before=f"{pieces[c.in_slot]}|{pieces[c.out_slot]}",
                            after=after,
                            changed=b is not None,
                            detail=detail,
                        )
                    )
                if b:
                    bonds.append(b)
            merged = self.merger.merge(bonds, pieces)
            if tracing:
                bond_word = "bond" if len(bonds) == 1 else "bonds"
                trace.append(
                    SolveStep(
                        iteration=it + 1,
                        stage="merge",
                        index=0,
                        rule=self.merger.describe(),
                        before="",
                        after=merged,
                        changed=True,
                        detail=f"{len(bonds)} {bond_word}, mode {self.merger.mode}",
                    )
                )
            out = self._core_apply_observed(merged, observer)
            cost += 1 + self.core_size()
            if tracing:
                core_s = merged
                for idx, d in enumerate(self.delegators):
                    prev = core_s
                    core_s = d.apply(core_s)
                    if isinstance(d, Delegator):
                        branch, branch_desc = d.chosen(prev)
                        detail = f"took {branch}-branch"
                    else:
                        branch_desc = d.describe()
                        detail = ""
                    trace.append(
                        SolveStep(
                            iteration=it + 1,
                            stage="delegator",
                            index=idx,
                            rule=d.describe(),
                            before=prev,
                            after=core_s,
                            changed=(core_s != prev),
                            detail=detail,
                        )
                    )
                head_prev = core_s
                core_s = self.head.apply(core_s)
                trace.append(
                    SolveStep(
                        iteration=it + 1,
                        stage="head",
                        index=0,
                        rule=self.head.describe(),
                        before=head_prev,
                        after=core_s,
                        changed=(core_s != head_prev),
                        detail="",
                    )
                )
            if observer is not None and x != out:
                observer(x, out)
            will_break = target is not None and out == target
            if will_break:
                break
            if tracing and it < max_iters:
                trace.append(
                    SolveStep(
                        iteration=it + 1,
                        stage="feedback",
                        index=0,
                        rule="feedback loop",
                        before=out,
                        after=out,
                        changed=False,
                        detail="sent back into the network",
                    )
                )
            y = out
            x = out
        return SolveResult(output=out, iterations=it + 1, cost=cost)

    def _core_apply_observed(
        self, s: str, observer: "Callable[[str, str], None] | None"
    ) -> str:
        """Apply delegators and head, optionally notifying ``observer`` of changes."""
        for d in self.delegators:
            prev = s
            s = d.apply(s)
            if observer is not None and s != prev:
                observer(prev, s)
        prev = s
        s = self.head.apply(s)
        if observer is not None and s != prev:
            observer(prev, s)
        return s

    def core_apply(self, s: str) -> str:
        """Apply delegators in order, then the head."""
        return self._core_apply_observed(s, None)

    def core_size(self, depth: int = 0) -> int:
        """Sum of delegator sizes plus head size."""
        if depth > 8:
            return 1
        return sum(d.size(depth + 1) for d in self.delegators) + self.head.size(depth + 1)

    def element_count(self, depth: int = 0) -> int:
        if depth > 8:
            return 1
        total = (
            2
            + len(self.connectors)
            + 1
            + self.core_size(depth)
        )
        return min(total, MAX_NODE_SIZE)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "network",
            "name": self.name,
            "split_in": self.split_in.to_dict(),
            "split_out": self.split_out.to_dict(),
            "connectors": [c.to_dict() for c in self.connectors],
            "merger": self.merger.to_dict(),
            "delegators": [d.to_dict() for d in self.delegators],
            "head": self.head.to_dict(),
            "max_iters": self.max_iters,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Network":
        return cls(
            name=d["name"],
            split_in=element_from_dict(d["split_in"]),
            split_out=element_from_dict(d["split_out"]),
            connectors=[element_from_dict(c) for c in d["connectors"]],
            merger=element_from_dict(d["merger"]),
            delegators=[element_from_dict(de) for de in d["delegators"]],
            head=element_from_dict(d["head"]),
            max_iters=int(d["max_iters"]),
        )
