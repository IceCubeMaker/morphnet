"""Tests for morphnet.evolve and morphnet.breeding."""
import random
import unittest

from morphnet.breeding import breed_next_gen, inject_node
from morphnet.elements import IOConnector, Merger, ModelNode, Node, Splitter
from morphnet.evolve import (
    Config,
    ModelScore,
    evaluate_model,
    mutate,
    random_network,
)
from morphnet.model import Network
from morphnet.problems import Problem
from morphnet.registry import ChampionRegistry, make_model_node
from morphnet.scoring import similarity


def _minimal_network(name: str, head: Node | None = None) -> Network:
    return Network(
        name=name,
        split_in=Splitter(0.5),
        split_out=Splitter(0.5),
        connectors=[IOConnector("il", "ol")],
        merger=Merger("take_first", ""),
        delegators=[],
        head=head or Node("", "", ""),
        max_iters=1,
    )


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


class TestEvolve(unittest.TestCase):
    def test_random_network_serializable(self):
        rng = random.Random(1)
        cfg = Config()
        for _ in range(50):
            net = random_network(rng, cfg)
            d = net.to_dict()
            net2 = Network.from_dict(d)
            self.assertEqual(d, net2.to_dict())
            self.assertLessEqual(net.element_count(), cfg.max_champion_nodes)

    def test_mutate_keeps_network_working(self):
        rng = random.Random(2)
        cfg = Config()
        net = random_network(rng, cfg)
        for _ in range(20):
            mutant = mutate(net, rng, 0.5, cfg)
            # Should run without error
            mutant.solve("hello")
            self.assertLessEqual(mutant.element_count(), cfg.max_champion_nodes)

    def test_breed_next_gen_exact_count_and_unique_names(self):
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
        # Champion clone survives structurally.
        self.assertTrue(any(n.element_count() == 5 for n in pop))

    def test_breed_next_gen_deterministic_names(self):
        cfg = Config(population=20, mutants_per_elite=1)
        registry = ChampionRegistry()
        registry._champions["a"] = make_model_node(
            _minimal_network("champ"), "a", loops=1, accuracy=1.0, cost=1
        )
        rng1 = random.Random(7)
        pop1 = breed_next_gen(registry, cfg, rng1, generation=2, pool=registry.nodes)
        rng2 = random.Random(7)
        pop2 = breed_next_gen(registry, cfg, rng2, generation=2, pool=registry.nodes)
        self.assertEqual([n.name for n in pop1], [n.name for n in pop2])

    def test_breed_champions_always_present(self):
        cfg = Config(population=30, mutants_per_elite=0, inject_prob=0.0)
        registry = ChampionRegistry()
        registry._champions["a"] = make_model_node(
            _minimal_network("champ"), "a", loops=1, accuracy=1.0, cost=1
        )
        rng = random.Random(5)
        pop = breed_next_gen(registry, cfg, rng, generation=1, pool=registry.nodes)
        # First individual should be a clone of the champion.
        self.assertEqual(pop[0].element_count(), 5)

    def test_inject_empty_registry_noop(self):
        rng = random.Random(6)
        cfg = Config()
        net = random_network(rng, cfg)
        injected = inject_node(net, rng, ChampionRegistry().nodes, cfg)
        self.assertEqual(net.to_dict(), injected.to_dict())

    def test_inject_adds_model_node(self):
        rng = random.Random(7)
        cfg = Config()
        registry = ChampionRegistry()
        registry._champions["a"] = make_model_node(
            _identity_network("champ"), "a", loops=1, accuracy=1.0, cost=1
        )
        net = random_network(rng, cfg)
        before = net.element_count()
        injected = inject_node(net, rng, registry.nodes, cfg)
        after = injected.element_count()
        self.assertGreater(after, before)
        self.assertTrue(
            any(isinstance(d, ModelNode) for d in injected.delegators)
            or isinstance(injected.head, ModelNode)
        )

    def test_evaluate_model_no_baselines(self):
        p1 = Problem(id="a", input="x", output="y")
        net = _minimal_network("n1", head=Node("", "y", ""))
        ms = evaluate_model(net, [p1], Config())
        self.assertAlmostEqual(ms.per_problem_acc["a"], 1.0)
        self.assertIn("a", ms.per_problem_iters)
        self.assertGreater(ms.fitness, 0.0)

    def test_mutate_model_node(self):
        rng = random.Random(8)
        cfg = Config()
        net = _identity_network()
        net.delegators = [ModelNode(problem_id="p", loops=5, accuracy=1.0, cost=1, network=net.to_dict())]
        mutant = mutate(net, rng, 1.0, cfg)
        # Mutation should run without error; loops stay clamped 1..16.
        for d in mutant.delegators:
            if isinstance(d, ModelNode):
                self.assertGreaterEqual(d.loops, 1)
                self.assertLessEqual(d.loops, 16)


if __name__ == "__main__":
    unittest.main()
