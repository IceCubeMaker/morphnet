"""Evolutionary operators: random generation, mutation, and evaluation."""
from __future__ import annotations

import random
import typing
from dataclasses import dataclass
from typing import Any

from morphnet.elements import (
    Delegator,
    IOConnector,
    Merger,
    ModelNode,
    Node,
    Splitter,
    element_from_dict,
)
from morphnet.model import Network, SolveResult
from morphnet.problems import Problem

__all__ = [
    "Config",
    "random_network",
    "mutate",
    "breed_next_gen",
    "inject_node",
    "ModelScore",
    "evaluate_model",
]


@dataclass(frozen=True, slots=True)
class Config:
    """Evolution hyperparameters."""

    population: int = 60
    generations: int = 50
    max_iters: int = 3
    seed: int = 1
    inject_prob: float = 0.5
    injections_per_model: int = 2
    mutation_rate: float = 0.25
    mutants_per_elite: int = 8
    speed_ref: float = 80.0
    size_ref: float = 60.0
    group_count: int = 20
    group_min_size: int = 2
    group_max_size: int = 5
    alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789 "
    out_dir: str = "runs"
    max_champion_nodes: int = 150
    speed: float = 1.0
    emergent_enabled: bool = True
    emergent_sample_rate: float = 0.02
    emergent_min_acc: float = 0.8
    emergent_max: int = 500
    emergent_max_pairs_per_model: int = 20
    emergent_usage_weight: float = 1.0
    sync_repo: str = ""
    sync_branch: str = "main"
    sync_every: int = 5

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        defaults = {f.name: f.default for f in cls.__dataclass_fields__.values()}
        merged = {**defaults, **d}
        hints = typing.get_type_hints(cls)
        typed: dict[str, Any] = {}
        for f in cls.__dataclass_fields__.values():
            val = merged.get(f.name, f.default)
            typ = hints.get(f.name)
            if typ is int:
                val = int(val)
            elif typ is float:
                val = float(val)
            elif typ is str:
                val = str(val)
            typed[f.name] = val
        if typed.get("emergent_usage_weight", 0) < 0:
            typed["emergent_usage_weight"] = 0.0
        return cls(**typed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "population": self.population,
            "generations": self.generations,
            "max_iters": self.max_iters,
            "seed": self.seed,
            "inject_prob": self.inject_prob,
            "injections_per_model": self.injections_per_model,
            "mutation_rate": self.mutation_rate,
            "mutants_per_elite": self.mutants_per_elite,
            "speed_ref": self.speed_ref,
            "size_ref": self.size_ref,
            "group_count": self.group_count,
            "group_min_size": self.group_min_size,
            "group_max_size": self.group_max_size,
            "alphabet": self.alphabet,
            "out_dir": self.out_dir,
            "max_champion_nodes": self.max_champion_nodes,
            "speed": self.speed,
            "emergent_enabled": self.emergent_enabled,
            "emergent_sample_rate": self.emergent_sample_rate,
            "emergent_min_acc": self.emergent_min_acc,
            "emergent_max": self.emergent_max,
            "emergent_max_pairs_per_model": self.emergent_max_pairs_per_model,
            "emergent_usage_weight": self.emergent_usage_weight,
            "sync_repo": self.sync_repo,
            "sync_branch": self.sync_branch,
            "sync_every": self.sync_every,
        }


@dataclass(frozen=True, slots=True)
class ModelScore:
    """Evaluation result for one network on the whole problem set."""

    model: Network
    per_problem: dict[str, float]
    per_problem_cost: dict[str, int]
    per_problem_acc: dict[str, float]
    per_problem_iters: dict[str, int]
    fitness: float
    elements: int


_SLOTS = ("il", "ir")
_O_SLOTS = ("ol", "or")
_MERGER_MODES = ("concat_b", "interleave", "take_first", "take_longest")
_FB_SLOTS = ("il", "ir")


def _rand_str(rng: random.Random, alphabet: str, min_len: int, max_len: int) -> str:
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(alphabet) for _ in range(length))


def random_element(rng: random.Random, cfg: Config, depth: int = 0) -> Node | Delegator:
    alphabet = cfg.alphabet
    if rng.random() < 0.25 * (0.5 ** depth) and depth < 3:
        return Delegator(
            a=_rand_str(rng, alphabet, 0, 4),
            then_branch=random_element(rng, cfg, depth + 1),
            else_branch=random_element(rng, cfg, depth + 1),
        )
    b = _rand_str(rng, alphabet, 0, 6)
    c = _rand_str(rng, alphabet, 0, 6)
    if rng.random() < 0.15:
        if rng.random() < 0.5:
            b = b + "$0"
        else:
            c = c + "$0"
    return Node(
        a=_rand_str(rng, alphabet, 0, 4),
        b=b,
        c=c,
    )


def random_network(rng: random.Random, cfg: Config) -> Network:
    name = f"rand-{rng.getrandbits(32):08x}"
    connectors: list[IOConnector] = []
    n_conn = rng.randint(1, 4)
    for _ in range(n_conn):
        connectors.append(
            IOConnector(
                in_slot=rng.choice(_SLOTS),
                out_slot=rng.choice(_O_SLOTS),
            )
        )
    merger = Merger(
        mode=rng.choice(_MERGER_MODES),
        sep=_rand_str(rng, cfg.alphabet, 0, 1),
        fallback_slot=rng.choice(_FB_SLOTS),
    )
    delegators = [random_element(rng, cfg, depth=0) for _ in range(rng.randint(0, 3))]
    return Network(
        name=name,
        split_in=Splitter(frac=rng.uniform(0.1, 0.9)),
        split_out=Splitter(frac=rng.uniform(0.1, 0.9)),
        connectors=connectors,
        merger=merger,
        delegators=delegators,
        head=random_element(rng, cfg, depth=0),
        max_iters=cfg.max_iters,
    )


def _copy_element(e: Any) -> Any:
    """Deep copy an element via JSON round-trip to keep it simple."""
    return element_from_dict(e.to_dict())


def _copy_network(net: Network) -> Network:
    return Network.from_dict(net.to_dict())


def _set_node_field(node: Node, rng: random.Random, cfg: Config) -> None:
    """In-place mutate one of a node's fields."""
    alphabet = cfg.alphabet
    field_name = rng.choice(("a", "b", "c"))
    if field_name == "a":
        node.a = _rand_str(rng, alphabet, 0, 4)
    elif field_name == "b":
        node.b = _rand_str(rng, alphabet, 0, 6)
    else:
        node.c = _rand_str(rng, alphabet, 0, 6)


def _all_subtrees(elem: Node | Delegator) -> list[Node | Delegator]:
    out = [elem]
    if isinstance(elem, Delegator):
        out.extend(_all_subtrees(elem.then_branch))
        out.extend(_all_subtrees(elem.else_branch))
    return out


def _replace_random_subtree(elem: Node | Delegator, rng: random.Random, cfg: Config) -> Node | Delegator:
    if isinstance(elem, Node):
        return random_element(rng, cfg, depth=0)
    if rng.random() < 0.3:
        return random_element(rng, cfg, depth=0)
    branch = rng.choice(("then", "else"))
    if branch == "then":
        elem.then_branch = _replace_random_subtree(elem.then_branch, rng, cfg)
    else:
        elem.else_branch = _replace_random_subtree(elem.else_branch, rng, cfg)
    return elem


def mutate(net: Network, rng: random.Random, rate: float, cfg: Config) -> Network:
    """Return a mutated deep copy; keeps total size capped around cfg.max_champion_nodes."""
    net = _copy_network(net)
    genes = (
        [net.split_in, net.split_out]
        + list(net.connectors)
        + [net.merger]
        + list(net.delegators)
        + [net.head]
    )
    for gene in genes:
        if rng.random() >= rate:
            continue
        if isinstance(gene, Splitter):
            gene.frac = rng.uniform(0.1, 0.9)
        elif isinstance(gene, IOConnector):
            gene.in_slot = rng.choice(_SLOTS)
            gene.out_slot = rng.choice(_O_SLOTS)
        elif isinstance(gene, Merger):
            gene.mode = rng.choice(_MERGER_MODES)
            gene.sep = _rand_str(rng, cfg.alphabet, 0, 1)
            gene.fallback_slot = rng.choice(_FB_SLOTS)
        elif isinstance(gene, Node):
            _set_node_field(gene, rng, cfg)
        elif isinstance(gene, Delegator):
            if rng.random() < 0.5:
                gene.then_branch, gene.else_branch = gene.else_branch, gene.then_branch
            else:
                if rng.random() < 0.5:
                    gene.then_branch = _replace_random_subtree(gene.then_branch, rng, cfg)
                else:
                    gene.else_branch = _replace_random_subtree(gene.else_branch, rng, cfg)
        elif isinstance(gene, ModelNode):
            choice = rng.random()
            if choice < 1.0 / 3.0:
                pass
            elif choice < 2.0 / 3.0:
                delta = 1 if rng.random() < 0.5 else -1
                gene.loops = max(1, min(gene.loops + delta, 16))
            else:
                new_el = random_element(rng, cfg)
                if gene is net.head:
                    net.head = new_el
                else:
                    for i, d in enumerate(net.delegators):
                        if d is gene:
                            net.delegators[i] = new_el
                            break
    # Hard cap on complexity
    while net.element_count() > cfg.max_champion_nodes:
        if net.delegators:
            net.delegators.pop()
        elif len(net.connectors) > 1:
            net.connectors.pop()
        else:
            break
    return net


def evaluate_model(
    net: Network,
    problems: "ProblemSet",
    cfg: Config,
    on_result: "Callable[[Problem, Network, SolveResult], Any] | None" = None,
) -> ModelScore:
    """Score a network on every problem; optionally notify per result."""
    per_problem: dict[str, float] = {}
    per_problem_cost: dict[str, int] = {}
    per_problem_acc: dict[str, float] = {}
    per_problem_iters: dict[str, int] = {}
    fitness = 0.0
    from morphnet.scoring import model_score, similarity

    elements = net.element_count()
    for prob in problems:
        result = net.solve(prob.input, target=prob.output)
        acc = similarity(result.output, prob.output)
        score = model_score(
            result,
            prob,
            elements=elements,
            speed_ref=cfg.speed_ref,
            size_ref=cfg.size_ref,
        )
        per_problem[prob.id] = score
        per_problem_cost[prob.id] = result.cost
        per_problem_acc[prob.id] = acc
        per_problem_iters[prob.id] = result.iterations
        fitness += score
        if on_result is not None:
            on_result(prob, net, result)
    return ModelScore(
        model=net,
        per_problem=per_problem,
        per_problem_cost=per_problem_cost,
        per_problem_acc=per_problem_acc,
        per_problem_iters=per_problem_iters,
        fitness=fitness,
        elements=elements,
    )


# Import breeding helpers at the bottom to avoid a circular import while keeping
# the public API on this module for backward compatibility.
from morphnet.breeding import breed_next_gen, inject_node  # noqa: E402
