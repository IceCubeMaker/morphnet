"""Champion registry: one reusable ModelNode per problem, plus group champions.

A problem's champion is the network that got closest to the target.  If several
networks are equally close, the cheaper one wins; if cost is equal too, the
smaller one wins.  Whenever a model is evaluated during training, a better
champion immediately replaces the previous one.  The stored node records how
many feedback loops the champion used, and it may be injected into later
networks just like a random element.

Group champions work the same way over a subset of problems: the model with the
best mean per-problem score across the group becomes a reusable node too, so
the pool of reusable nodes is base random nodes + individual champions +
group champions.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

from morphnet.elements import ModelNode, Node
from morphnet.model import Network
from morphnet.problems import Problem
from morphnet.scoring import similarity

__all__ = ["ChampionRegistry", "make_model_node", "plan_groups"]


def plan_groups(
    problem_ids: list[str],
    rng: random.Random,
    count: int,
    min_size: int,
    max_size: int,
) -> list[list[str]]:
    """Sample ``count`` distinct problem subsets for group champions.

    Sizes are clamped to ``[max(2, min_size), min(max_size, len(problem_ids))]``.
    Subsets are deduplicated by their stable ``group_id``.  Returns ``[]`` when
    there are fewer than 2 problems or when no distinct subsets can be found.
    The loop is capped at ``200 * count`` attempts so tiny spaces cannot hang.
    """
    if len(problem_ids) < 2:
        return []
    upper = min(max_size, len(problem_ids))
    lower = max(2, min_size)
    if lower > upper:
        return []
    seen: set[str] = set()
    groups: list[list[str]] = []
    max_attempts = 200 * count
    attempts = 0
    while len(groups) < count and attempts < max_attempts:
        attempts += 1
        size = rng.randint(lower, upper)
        members = sorted(rng.sample(problem_ids, size))
        gid = group_id(members)
        if gid in seen:
            continue
        seen.add(gid)
        groups.append(members)
    return groups


def group_id(members: Iterable[str]) -> str:
    """Stable short id for a group of problem ids."""
    key = "+".join(sorted(members))
    digest = hashlib.sha1(key.encode()).hexdigest()
    return f"grp-{digest[:8]}"


class ChampionRegistry:
    """Stores at most one ModelNode per problem id and per group id."""

    def __init__(
        self,
        champions: dict[str, ModelNode] | None = None,
        groups: dict[str, ModelNode] | None = None,
        group_defs: list[list[str]] | None = None,
    ) -> None:
        self._champions: dict[str, ModelNode] = dict(champions or {})
        self._groups: dict[str, ModelNode] = dict(groups or {})
        self.group_defs: list[list[str]] = [list(g) for g in (group_defs or [])]

    @property
    def nodes(self) -> list[ModelNode]:
        return list(self._champions.values()) + list(self._groups.values())

    @property
    def champions(self) -> dict[str, ModelNode]:
        return self._champions

    @property
    def groups(self) -> dict[str, ModelNode]:
        return self._groups

    @property
    def group_nodes(self) -> list[ModelNode]:
        return list(self._groups.values())

    def get(self, problem_id: str) -> ModelNode | None:
        return self._champions.get(problem_id)

    def get_group(self, gid: str) -> ModelNode | None:
        return self._groups.get(gid)

    def consider(
        self,
        problem: Problem,
        net: Network,
        result: "SolveResult",
        generation: int,
    ) -> bool:
        """Replace the stored champion if ``net`` is better."""
        acc = similarity(result.output, problem.output)
        cur = self._champions.get(problem.id)
        if cur is None:
            self._champions[problem.id] = make_model_node(
                net, problem.id, loops=result.iterations, accuracy=acc, cost=result.cost
            )
            return True

        better = False
        if acc > cur.accuracy + 1e-9:
            better = True
        elif abs(acc - cur.accuracy) <= 1e-9 and result.cost < cur.cost:
            better = True
        elif (
            abs(acc - cur.accuracy) <= 1e-9
            and result.cost == cur.cost
            and net.element_count() < cur_size(cur)
        ):
            better = True

        if better:
            self._champions[problem.id] = make_model_node(
                net, problem.id, loops=result.iterations, accuracy=acc, cost=result.cost
            )
            return True
        return False

    def set_group_defs(self, groups: list[list[str]]) -> None:
        """Record the group definitions used for this run."""
        self.group_defs = [list(g) for g in groups]

    def consider_group(
        self,
        members: list[str],
        net: Network,
        agg: float,
        total_cost: int,
        loops: int,
        generation: int,
    ) -> bool:
        """Replace the stored group champion if ``net`` is better on average."""
        gid = group_id(members)
        cur = self._groups.get(gid)
        if cur is None:
            self._groups[gid] = make_model_node(
                net,
                gid,
                loops=loops,
                accuracy=agg,
                cost=total_cost,
                members=members,
            )
            return True

        better = False
        if agg > cur.accuracy + 1e-9:
            better = True
        elif abs(agg - cur.accuracy) <= 1e-9 and total_cost < cur.cost:
            better = True
        elif (
            abs(agg - cur.accuracy) <= 1e-9
            and total_cost == cur.cost
            and net.element_count() < cur_size(cur)
        ):
            better = True

        if better:
            self._groups[gid] = make_model_node(
                net,
                gid,
                loops=loops,
                accuracy=agg,
                cost=total_cost,
                members=members,
            )
            return True
        return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": 3,
            "champions": {pid: node.to_dict() for pid, node in self._champions.items()},
            "groups": {gid: node.to_dict() for gid, node in self._groups.items()},
            "group_defs": [list(g) for g in self.group_defs],
        }

    def save(self, path: Path | str) -> None:
        from morphnet.store import save_json

        save_json(path, self.as_dict())

    @classmethod
    def load(cls, path: Path | str) -> "ChampionRegistry":
        from morphnet.store import load_json

        try:
            data = load_json(path)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        version = data.get("version")
        if version not in (1, 2, 3):
            return cls()
        champs = data.get("champions", {})
        if not isinstance(champs, dict):
            return cls()
        groups = data.get("groups", {}) if version == 3 else {}
        if not isinstance(groups, dict):
            groups = {}
        group_defs = data.get("group_defs", []) if version == 3 else []
        if not isinstance(group_defs, list):
            group_defs = []
        return cls(
            {pid: ModelNode.from_dict(d) for pid, d in champs.items()},
            {gid: ModelNode.from_dict(d) for gid, d in groups.items()},
            group_defs,
        )

    def __len__(self) -> int:
        return len(self._champions)

    def __contains__(self, problem_id: str) -> bool:
        return problem_id in self._champions

    def items(self) -> list[tuple[str, ModelNode]]:
        return list(self._champions.items())

    def keys(self) -> list[str]:
        return list(self._champions.keys())


def cur_size(node: ModelNode) -> int:
    """Element count of the network stored inside a champion node."""
    return Network.from_dict(node.network).element_count()


def make_model_node(
    net: Network,
    problem_id: str,
    *,
    loops: int,
    accuracy: float,
    cost: int,
    members: Iterable[str] = (),
) -> ModelNode:
    """Serialize a network into a reusable ModelNode.

    The network dict is deep-copied and any ModelNode nested at depth >= 2 is
    replaced by an identity node.  This caps model-node nesting at two levels,
    preventing unbounded recursion and runaway cost.
    """
    loops = max(1, min(loops, 16))
    raw: dict = json.loads(json.dumps(net.to_dict()))
    stripped = _strip_deep_model_nodes(raw, depth=0)
    return ModelNode(
        problem_id=problem_id,
        loops=loops,
        accuracy=accuracy,
        cost=cost,
        network=stripped,
        members=tuple(sorted(members)),
    )


def _strip_deep_model_nodes(d: dict, *, depth: int) -> dict:
    """Replace ModelNodes nested at depth >= 2 with an identity node.

    ``depth`` is the nesting level of the ModelNode whose network we are
    currently walking.  The outermost champion's own network is walked at
    depth 0; a ModelNode found inside it is at depth 1 and is kept.  Its
    inner network is walked at depth 1, where any further ModelNode is at
    depth 2 and is stripped.  This keeps the nesting cap at 2.
    """
    kind = d.get("kind")
    if kind == "network":
        d["delegators"] = [_strip_deep_model_nodes(e, depth=depth) for e in d.get("delegators", [])]
        d["head"] = _strip_deep_model_nodes(d["head"], depth=depth)
        return d
    if kind == "model_node":
        node_depth = depth + 1
        if node_depth >= 2:
            return Node(a="", b="$0", c="$0").to_dict()
        d["network"] = _strip_deep_model_nodes(d["network"], depth=node_depth)
        return d
    if kind == "delegator":
        d["then_branch"] = _strip_deep_model_nodes(d["then_branch"], depth=depth)
        d["else_branch"] = _strip_deep_model_nodes(d["else_branch"], depth=depth)
        return d
    return d
