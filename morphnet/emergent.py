"""Emergent-problem registry: observed I/O pairs become reusable champion nodes."""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from morphnet.elements import ModelNode
from morphnet.model import Network, SolveResult
from morphnet.problems import Problem
from morphnet.registry import make_model_node
from morphnet.scoring import similarity

__all__ = ["EmergentRegistry"]


def _em_problem_id(inp: str, out: str) -> str:
    digest = hashlib.sha1((inp + "\0" + out).encode()).hexdigest()[:8]
    return f"em-{digest}"


class EmergentRegistry:
    """Stores observed (input, output) pairs and their champion model nodes."""

    PREFIX = "em-"

    def __init__(
        self,
        problems: dict[str, Problem] | None = None,
        champions: dict[str, ModelNode] | None = None,
        uses: dict[str, int] | None = None,
    ) -> None:
        self._problems: dict[str, Problem] = dict(problems or {})
        self._champions: dict[str, ModelNode] = dict(champions or {})
        self.uses: dict[str, int] = dict(uses or {})
        self.usage_weight: float = 1.0

    @staticmethod
    def problem_id(inp: str, out: str) -> str:
        """Stable short id for an observed (input, output) pair."""
        return _em_problem_id(inp, out)

    def observe(self, inp: str, out: str, max_problems: int) -> Problem | None:
        """Register or retrieve an emergent problem for the observed pair.

        Returns ``None`` when the pair is rejected (identical strings, both
        empty, too long, or the registry is full and the pair is new).
        """
        if inp == out:
            return None
        if inp == "" and out == "":
            return None
        if len(inp) > 200 or len(out) > 200:
            return None
        pid = self.problem_id(inp, out)
        if pid in self._problems:
            return self._problems[pid]
        if len(self._problems) >= max_problems:
            return None
        problem = Problem(id=pid, input=inp, output=out, kind="emergent")
        self._problems[pid] = problem
        return problem

    def consider(
        self,
        problem: Problem,
        net: Network,
        result: SolveResult,
        min_acc: float,
        generation: int,
    ) -> bool:
        """Store ``net`` as champion for ``problem`` if it is good enough."""
        acc = similarity(result.output, problem.output)
        if acc < min_acc:
            return False

        pid = problem.id
        cur = self._champions.get(pid)
        if cur is None:
            self._champions[pid] = make_model_node(
                net, pid, loops=result.iterations, accuracy=acc, cost=result.cost
            )
            self._bump(problem, acc)
            return True

        better = False
        if acc > cur.accuracy + 1e-9:
            better = True
        elif abs(acc - cur.accuracy) <= 1e-9 and result.cost < cur.cost:
            better = True
        elif (
            abs(acc - cur.accuracy) <= 1e-9
            and result.cost == cur.cost
            and net.element_count() < Network.from_dict(cur.network).element_count()
        ):
            better = True

        if better:
            self._champions[pid] = make_model_node(
                net, pid, loops=result.iterations, accuracy=acc, cost=result.cost
            )
            self._bump(problem, acc)
            return True
        return False

    def _bump(self, problem: Problem, acc: float) -> None:
        problem.best_acc = max(problem.best_acc, acc)
        problem.evals += 1
        problem.score += acc ** 2 if acc >= 0.5 else 0.0

    def nodes(self) -> list[ModelNode]:
        """All champion model nodes, in insertion order."""
        return list(self._champions.values())

    def items(self) -> list[tuple[Problem, ModelNode | None]]:
        """All problems paired with their champion node, if any."""
        return [(p, self._champions.get(pid)) for pid, p in self._problems.items()]

    def update_usage(self, counts: Mapping[str, int]) -> None:
        """Accumulate usage counts only for problem ids this registry knows."""
        for pid, n in counts.items():
            if pid in self._problems:
                self.uses[pid] = self.uses.get(pid, 0) + n

    def weights(self, max_weight: float = 50.0) -> list[float]:
        """Relative multipliers for each champion node, always >= 1.0."""
        result: list[float] = []
        for node in self.nodes():
            uses = self.uses.get(node.problem_id, 0)
            result.append(max(1.0, min(1.0 + self.usage_weight * uses, max_weight)))
        return result

    def sample(self, rng: random.Random) -> ModelNode | None:
        """Weighted random champion node, or ``None`` when empty."""
        nodes = self.nodes()
        if not nodes:
            return None
        return rng.choices(nodes, weights=self.weights(), k=1)[0]

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "problems": [p.to_dict() for p in self._problems.values()],
            "champions": {pid: node.to_dict() for pid, node in self._champions.items()},
            "uses": dict(self.uses),
        }

    def save(self, path: Path | str) -> None:
        from morphnet.store import save_json

        save_json(path, self.as_dict())

    @classmethod
    def load(cls, path: Path | str) -> "EmergentRegistry":
        from morphnet.store import load_json

        try:
            data = load_json(path)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        if data.get("version") != 1:
            return cls()
        problems_raw = data.get("problems", [])
        champions_raw = data.get("champions", {})
        uses_raw = data.get("uses", {})
        if not isinstance(problems_raw, list) or not isinstance(champions_raw, dict):
            return cls()
        if not isinstance(uses_raw, dict):
            uses_raw = {}
        try:
            problems = {p.id: p for p in (Problem.from_dict(d) for d in problems_raw)}
            champions = {
                pid: ModelNode.from_dict(d) for pid, d in champions_raw.items()
            }
            uses = {str(k): int(v) for k, v in uses_raw.items()}
        except (KeyError, TypeError, ValueError):
            return cls()
        return cls(problems, champions, uses)

    def __len__(self) -> int:
        return len(self._problems)

    def __contains__(self, problem_id: str) -> bool:
        return problem_id in self._problems
