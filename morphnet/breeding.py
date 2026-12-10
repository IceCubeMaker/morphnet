"""Breeding helpers: next-generation construction and champion-node injection."""
from __future__ import annotations

import random
from collections.abc import Sequence

from morphnet.elements import ModelNode, Node
from morphnet.model import Network
from morphnet.registry import ChampionRegistry

__all__ = ["breed_next_gen", "inject_node", "NodePool"]


class NodePool:
    """A collection of ModelNodes with optional sampling weights."""

    def __init__(
        self,
        nodes: Sequence[ModelNode],
        weights: Sequence[float] | None = None,
    ) -> None:
        self.nodes = list(nodes)
        self.weights = list(weights) if weights is not None else None

    def __len__(self) -> int:
        return len(self.nodes)

    def sample(self, rng: random.Random) -> ModelNode | None:
        """Return a weighted or uniform random node, or ``None`` if empty."""
        if not self.nodes:
            return None
        if self.weights is not None:
            if any(w > 0 for w in self.weights):
                return rng.choices(
                    self.nodes,
                    weights=[max(0.0, w) for w in self.weights],
                    k=1,
                )[0]
        return rng.choice(self.nodes)


def _coerce_pool(pool: NodePool | Sequence[ModelNode]) -> NodePool:
    if isinstance(pool, NodePool):
        return pool
    return NodePool(pool)


def breed_next_gen(
    registry: ChampionRegistry,
    cfg: "Config",
    rng: random.Random,
    generation: int,
    pool: NodePool | Sequence[ModelNode] = (),
) -> list[Network]:
    """Build the next population from champions, mutants, and fresh randoms."""
    from morphnet.evolve import mutate, random_network

    pool = _coerce_pool(pool)
    new_pop: list[Network] = []
    idx = 0

    def push(net: Network) -> None:
        nonlocal idx
        net = Network.from_dict(net.to_dict())
        net.name = f"g{generation}-m{idx}-{rng.getrandbits(16):04x}"
        idx += 1
        new_pop.append(net)

    clone_budget = max(1, cfg.population // 8)
    sampled: list[ModelNode] = []
    if pool.nodes:
        n_sample = min(clone_budget, len(pool.nodes))
        sampled = rng.sample(pool.nodes, n_sample)

    clones = [Network.from_dict(mn.network) for mn in sampled]

    mutant_budget = max(1, cfg.population // 4)
    mutants: list[Network] = []
    if sampled and cfg.mutants_per_elite > 0:
        per_clone = max(1, mutant_budget // len(clones))
        for base in clones:
            count = min(cfg.mutants_per_elite, per_clone)
            for _ in range(count):
                mutants.append(mutate(base, rng, cfg.mutation_rate, cfg))
                if len(mutants) >= mutant_budget:
                    break
            if len(mutants) >= mutant_budget:
                break

    fresh_target = max(cfg.population // 2, cfg.population - len(clones) - len(mutants))
    fresh: list[Network] = []
    for _ in range(fresh_target):
        net = random_network(rng, cfg)
        if rng.random() < cfg.inject_prob:
            for _ in range(cfg.injections_per_model):
                net = inject_node(net, rng, pool, cfg)
        fresh.append(net)

    for net in clones:
        push(net)
    for net in mutants:
        push(net)
    for net in fresh:
        push(net)

    while len(new_pop) < cfg.population:
        net = random_network(rng, cfg)
        if rng.random() < cfg.inject_prob:
            for _ in range(cfg.injections_per_model):
                net = inject_node(net, rng, pool, cfg)
        push(net)

    return new_pop[: cfg.population]


def inject_node(
    net: Network,
    rng: random.Random,
    pool: NodePool | Sequence[ModelNode],
    cfg: "Config | None" = None,
) -> Network:
    """Deep-copy ``net`` and graft in a random ModelNode from ``pool``."""
    pool = _coerce_pool(pool)
    if not pool.nodes:
        return net
    net = Network.from_dict(net.to_dict())
    donor = pool.sample(rng)
    if donor is None:
        return net
    node = ModelNode.from_dict(donor.to_dict())
    max_nodes = cfg.max_champion_nodes if cfg is not None else 150
    injected_at_head = False
    if rng.random() < 0.5:
        net.head = node
        injected_at_head = True
    else:
        net.delegators.append(node)
        while net.delegators and net.element_count() > max_nodes:
            net.delegators.pop(0)
    if net.element_count() > max_nodes:
        identity = Node(a="", b="$0", c="$0")
        if injected_at_head:
            net.head = identity
        elif net.delegators and net.delegators[-1] is node:
            net.delegators[-1] = identity
    return net
