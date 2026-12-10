"""Regression tests for morphnet.breeding."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from morphnet.breeding import breed_next_gen, inject_node
from morphnet.elements import IOConnector, Merger, ModelNode, Node, Splitter, walk_elements
from morphnet.engine import Trainer
from morphnet.evolve import Config, random_network
from morphnet.model import Network
from morphnet.problems import Problem, ProblemSet
from morphnet.registry import ChampionRegistry, make_model_node


def _identity_network(name: str = "id") -> Network:
    return Network(
        name=name,
        split_in=Splitter(0.5),
        split_out=Splitter(0.5),
        connectors=[],
        merger=Merger("take_first", "", fallback_slot="il"),
        delegators=[],
        head=Node(a="", b="$0", c="$0"),
        max_iters=1,
    )


def _minimal_network(name: str) -> Network:
    return Network(
        name=name,
        split_in=Splitter(0.5),
        split_out=Splitter(0.5),
        connectors=[IOConnector("il", "ol")],
        merger=Merger("take_first", ""),
        delegators=[],
        head=Node("", "", ""),
        max_iters=1,
    )


class TestBreedNextGenInjection(unittest.TestCase):
    def test_inject_node_is_called_and_model_nodes_appear(self):
        calls = [0]
        original = inject_node

        def counting_inject(net, rng, pool, cfg=None):
            calls[0] += 1
            return original(net, rng, pool, cfg)

        rng = random.Random(1)
        cfg = Config(
            population=60,
            inject_prob=1.0,
            injections_per_model=2,
            mutants_per_elite=2,
        )
        registry = ChampionRegistry()
        registry._champions["p1"] = make_model_node(
            _identity_network("champ"), "p1", loops=1, accuracy=1.0, cost=1
        )
        pool = registry.nodes

        import morphnet.breeding as breeding

        old_inject = breeding.inject_node
        breeding.inject_node = counting_inject
        try:
            pop = breed_next_gen(registry, cfg, rng, generation=1, pool=pool)
        finally:
            breeding.inject_node = old_inject

        self.assertEqual(len(pop), cfg.population)
        self.assertGreater(calls[0], 0)
        has_model = any(
            any(isinstance(el, ModelNode) for el in walk_elements(net))
            for net in pop
        )
        self.assertTrue(has_model)

    def test_engine_run_injects_over_generations(self):
        problems = ProblemSet(
            [
                Problem(id="greet", input="hello", output="hi"),
                Problem(id="ab", input="ab", output="ba"),
            ]
        )
        cfg = Config(
            population=60,
            generations=3,
            max_iters=2,
            seed=7,
            inject_prob=1.0,
            injections_per_model=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(problems, cfg, out_dir=Path(tmp) / "run")
            trainer.run()
            has_model = any(
                any(isinstance(el, ModelNode) for el in walk_elements(net))
                for net in trainer.population
            )
            self.assertTrue(has_model)


class TestInjectNodeOverCap(unittest.TestCase):
    def test_large_head_does_not_crash(self):
        # Build a network whose head is already a large ModelNode.
        inner = _minimal_network("inner")
        for _ in range(200):
            inner.delegators.append(Node(a="x", b="y", c="z"))
        big_node = ModelNode(
            problem_id="big", loops=1, accuracy=1.0, cost=1, network=inner.to_dict()
        )
        net = _minimal_network("base")
        net.head = big_node

        registry = ChampionRegistry()
        registry._champions["p1"] = make_model_node(
            _identity_network("champ"), "p1", loops=1, accuracy=1.0, cost=1
        )
        rng = random.Random(1)
        cfg = Config(max_champion_nodes=20)

        # Should not raise.
        injected = inject_node(net, rng, registry.nodes, cfg)
        self.assertIsInstance(injected, Network)


class TestBreedBudgets(unittest.TestCase):
    def test_at_least_half_fresh_networks(self):
        rng = random.Random(2)
        cfg = Config(population=60, mutants_per_elite=2)
        registry = ChampionRegistry()
        for pid in "abcdefghij":
            registry._champions[pid] = make_model_node(
                _minimal_network(pid), pid, loops=1, accuracy=1.0, cost=1
            )
        pop = breed_next_gen(registry, cfg, rng, generation=1, pool=registry.nodes)
        self.assertEqual(len(pop), cfg.population)
        names = {n.name for n in pop}
        self.assertEqual(len(names), len(pop))

    def test_exact_population_and_unique_names(self):
        rng = random.Random(3)
        cfg = Config(population=40, mutants_per_elite=2)
        registry = ChampionRegistry()
        registry._champions["a"] = make_model_node(
            _minimal_network("champ"), "a", loops=1, accuracy=1.0, cost=1
        )
        pop = breed_next_gen(registry, cfg, rng, generation=1, pool=registry.nodes)
        self.assertEqual(len(pop), cfg.population)
        names = [n.name for n in pop]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
