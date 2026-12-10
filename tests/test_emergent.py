"""Tests for morphnet.emergent and observer integration."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from morphnet.elements import IOConnector, Merger, ModelNode, Node, Splitter, walk_elements
from morphnet.emergent import EmergentRegistry
from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.model import Network, SolveResult
from morphnet.problems import Problem, ProblemSet
from morphnet.registry import make_model_node


class _DummyNet:
    """Tiny network-like object for consider() tests."""

    def __init__(self, name: str, elements: int = 1):
        self.name = name
        self._elements = elements

    def element_count(self) -> int:
        return self._elements

    def to_dict(self):
        return {
            "kind": "network",
            "name": self.name,
            "split_in": {"kind": "splitter", "frac": 0.5},
            "split_out": {"kind": "splitter", "frac": 0.5},
            "connectors": [],
            "merger": {"kind": "merger", "mode": "take_first", "sep": "", "fallback_slot": "il"},
            "delegators": [],
            "head": {"kind": "node", "a": "", "b": "$0", "c": "$0"},
            "max_iters": 1,
        }


class TestEmergentRegistry(unittest.TestCase):
    def test_problem_id_prefix_and_stable(self):
        self.assertTrue(EmergentRegistry.problem_id("a", "b").startswith("em-"))
        self.assertEqual(
            EmergentRegistry.problem_id("a", "b"),
            EmergentRegistry.problem_id("a", "b"),
        )

    def test_observe_dedupes(self):
        reg = EmergentRegistry()
        p1 = reg.observe("a", "b", 10)
        p2 = reg.observe("a", "b", 10)
        self.assertIs(p1, p2)
        self.assertEqual(len(reg), 1)
        self.assertEqual(p1.kind, "emergent")

    def test_observe_rejects_identity_and_empty(self):
        reg = EmergentRegistry()
        self.assertIsNone(reg.observe("x", "x", 10))
        self.assertIsNone(reg.observe("", "", 10))

    def test_observe_rejects_too_long(self):
        reg = EmergentRegistry()
        long_s = "x" * 201
        self.assertIsNone(reg.observe(long_s, "y", 10))
        self.assertIsNone(reg.observe("y", long_s, 10))

    def test_observe_caps_at_max(self):
        reg = EmergentRegistry()
        for i in range(3):
            p = reg.observe(f"in{i}", f"out{i}", 3)
            self.assertIsNotNone(p)
        self.assertIsNone(reg.observe("new", "new", 3))
        # Existing pair still retrievable.
        self.assertIsNotNone(reg.observe("in0", "out0", 3))

    def test_consider_respects_min_acc(self):
        reg = EmergentRegistry()
        net = _DummyNet("n1")
        problem = Problem(id="em-abc", input="a", output="b", kind="emergent")
        res = SolveResult(output="x", iterations=1, cost=1)
        self.assertFalse(reg.consider(problem, net, res, min_acc=0.8, generation=1))
        self.assertEqual(len(reg.nodes()), 0)

    def test_consider_replace_rule(self):
        reg = EmergentRegistry()
        p = Problem(id="em-abc", input="a", output="b", kind="emergent")

        net1 = _DummyNet("n1", elements=10)
        reg.consider(p, net1, SolveResult(output="b", iterations=1, cost=10), 0.8, 1)
        self.assertEqual(reg.nodes()[0].cost, 10)
        self.assertEqual(reg.nodes()[0].accuracy, 1.0)

        # Equal accuracy, lower cost wins.
        net2 = _DummyNet("n2", elements=10)
        reg.consider(p, net2, SolveResult(output="b", iterations=1, cost=5), 0.8, 2)
        self.assertEqual(reg.nodes()[0].cost, 5)
        self.assertEqual(reg.nodes()[0].network["name"], "n2")

    def test_persistence_roundtrip(self):
        reg = EmergentRegistry()
        problem = reg.observe("a", "b", 10)
        net = _DummyNet("n1")
        reg.consider(problem, net, SolveResult(output="b", iterations=1, cost=1), 0.8, 1)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "emergent.json"
            reg.save(path)
            loaded = EmergentRegistry.load(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(loaded.nodes()), 1)

    def test_load_corrupt_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "emergent.json"
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(len(EmergentRegistry.load(path)), 0)

    def test_nodes_returns_champions(self):
        reg = EmergentRegistry()
        p = reg.observe("a", "b", 10)
        reg.consider(p, _DummyNet("n"), SolveResult(output="b", iterations=1, cost=1), 0.8, 1)
        nodes = reg.nodes()
        self.assertEqual(len(nodes), 1)
        self.assertIsInstance(nodes[0], ModelNode)

    def test_items(self):
        reg = EmergentRegistry()
        p = reg.observe("a", "b", 10)
        items = reg.items()
        self.assertEqual(len(items), 1)
        self.assertIs(items[0][0], p)
        self.assertIsNone(items[0][1])


class TestNetworkObserver(unittest.TestCase):
    def _net(self, head: Node, delegators=None) -> Network:
        return Network(
            name="test",
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[IOConnector("il", "ol")],
            merger=Merger("take_first", ""),
            delegators=delegators or [],
            head=head,
            max_iters=2,
        )

    def test_observer_none_equals_no_observer(self):
        net = self._net(Node("", "out", ""))
        r1 = net.solve("abc")
        r2 = net.solve("abc", observer=None)
        self.assertEqual(r1, r2)

    def test_observer_records_changes(self):
        net = self._net(Node("b", "x", "y"), delegators=[Node("a", "m", "n")])
        seen: list[tuple[str, str]] = []
        net.solve("abc", observer=lambda a, b: seen.append((a, b)))
        changes = [pair for pair in seen if pair[0] != pair[1]]
        self.assertTrue(any(pair[1] in ("m", "n", "x", "y") for pair in changes))


class TestEngineEmergent(unittest.TestCase):
    def _demo_problems(self) -> ProblemSet:
        return ProblemSet(
            [
                Problem(id="greet", input="hello", output="hi"),
                Problem(id="ab", input="ab", output="ba"),
                Problem(id="zero", input="0", output="1"),
                Problem(id="cat", input="cat", output="dog"),
                Problem(id="abc", input="abc", output="cba"),
            ]
        )

    def test_emergent_integration(self):
        problems = self._demo_problems()
        cfg = Config(
            population=30,
            generations=2,
            max_iters=2,
            seed=7,
            inject_prob=1.0,
            emergent_enabled=True,
            emergent_sample_rate=1.0,
            emergent_min_acc=0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(problems, cfg, out_dir=Path(tmp) / "run")
            result = trainer.run()
        self.assertGreater(len(trainer.emergent), 0)
        self.assertGreater(result.generations[-1].emergent_count, 0)

        # Emergent nodes are passed into breeding and can be injected.
        from morphnet.breeding import inject_node
        from morphnet.evolve import random_network

        net = random_network(trainer.rng, cfg)
        injected = inject_node(net, trainer.rng, trainer.emergent.nodes(), cfg)
        found = False
        for d in injected.delegators:
            if isinstance(d, ModelNode) and d.problem_id.startswith("em-"):
                found = True
        if isinstance(injected.head, ModelNode) and injected.head.problem_id.startswith("em-"):
            found = True
        self.assertTrue(found)


class TestWalkElements(unittest.TestCase):
    def _minimal_net(self, head: Node, delegators=None) -> Network:
        return Network(
            name="test",
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[IOConnector("il", "ol")],
            merger=Merger("take_first", ""),
            delegators=delegators or [],
            head=head,
            max_iters=2,
        )

    def test_walks_model_node_stored_network(self):
        inner = self._minimal_net(Node("a", "b", "c"))
        node = ModelNode(
            problem_id="p1", loops=1, accuracy=1.0, cost=1, network=inner.to_dict()
        )
        net = self._minimal_net(Node("", "$0", "$0"), delegators=[node])
        found = list(walk_elements(net))
        self.assertIn(node, found)
        self.assertTrue(any(isinstance(e, Splitter) for e in found))

    def test_terminates_on_self_similar_structure(self):
        node = ModelNode(
            problem_id="p1", loops=1, accuracy=1.0, cost=1, network={}
        )
        # Manually create a self-referential _core so id() repeats.
        net = self._minimal_net(Node("", "$0", "$0"), delegators=[node])
        node._core = net
        # Should finish without infinite recursion.
        found = list(walk_elements(net))
        self.assertIn(node, found)


class TestNodePool(unittest.TestCase):
    def _node(self, pid: str) -> ModelNode:
        net = Network(
            name=pid,
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[],
            merger=Merger("take_first", "", fallback_slot="il"),
            delegators=[],
            head=Node(a="", b="$0", c="$0"),
            max_iters=1,
        )
        return make_model_node(net, pid, loops=1, accuracy=1.0, cost=1)

    def test_uniform_sample(self):
        from morphnet.breeding import NodePool

        nodes = [self._node("a"), self._node("b")]
        pool = NodePool(nodes)
        rng = random.Random(1)
        self.assertIn(pool.sample(rng), nodes)

    def test_weighted_sample_prefers_heavy(self):
        from morphnet.breeding import NodePool

        nodes = [self._node("a"), self._node("b")]
        pool = NodePool(nodes, weights=[1.0, 100.0])
        rng = random.Random(1)
        hits = sum(1 for _ in range(1000) if pool.sample(rng).problem_id == "b")
        self.assertGreater(hits, 900)

    def test_zero_weights_fall_back_to_uniform(self):
        from morphnet.breeding import NodePool

        nodes = [self._node("a"), self._node("b")]
        pool = NodePool(nodes, weights=[0.0, 0.0])
        rng = random.Random(1)
        for _ in range(100):
            self.assertIn(pool.sample(rng), nodes)


if __name__ == "__main__":
    unittest.main()
