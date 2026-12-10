"""Tests for morphnet.registry."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from morphnet.elements import IOConnector, Merger, ModelNode, Node, Splitter
from morphnet.model import Network, SolveResult
from morphnet.problems import Problem
from morphnet.registry import ChampionRegistry, group_id, make_model_node, plan_groups
from morphnet.scoring import similarity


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


class TestRegistry(unittest.TestCase):
    def _problem(self, pid: str = "p") -> Problem:
        return Problem(id=pid, input="x", output="y")

    def _result(self, output: str = "y", cost: int = 10, iters: int = 1) -> SolveResult:
        return SolveResult(output=output, iterations=iters, cost=cost)

    def test_empty_consider_replaces(self):
        registry = ChampionRegistry()
        net = _identity_network("n1")
        replaced = registry.consider(self._problem(), net, self._result(), 0)
        self.assertTrue(replaced)
        self.assertEqual(len(registry), 1)

    def test_higher_accuracy_wins(self):
        registry = ChampionRegistry()
        p = self._problem()
        net = _identity_network("n1")
        registry.consider(p, net, self._result(output="x", cost=10), 0)
        self.assertEqual(registry.get("p").accuracy, similarity("x", "y"))
        replaced = registry.consider(p, net, self._result(output="y", cost=100), 0)
        self.assertTrue(replaced)
        self.assertAlmostEqual(registry.get("p").accuracy, 1.0)

    def test_equal_accuracy_lower_cost_wins(self):
        registry = ChampionRegistry()
        p = self._problem()
        net = _identity_network("n1")
        registry.consider(p, net, self._result(cost=100), 0)
        replaced = registry.consider(p, net, self._result(cost=10), 0)
        self.assertTrue(replaced)
        self.assertEqual(registry.get("p").cost, 10)

    def test_equal_accuracy_and_cost_smaller_wins(self):
        registry = ChampionRegistry()
        p = self._problem()
        big = _identity_network("big")
        big.delegators = [Node("", "", "")]
        small = _identity_network("small")
        registry.consider(p, big, self._result(cost=5), 0)
        replaced = registry.consider(p, small, self._result(cost=5), 0)
        self.assertTrue(replaced)
        self.assertEqual(registry.get("p").network["name"], "small")

    def test_worse_loses(self):
        registry = ChampionRegistry()
        p = self._problem()
        net = _identity_network("n1")
        registry.consider(p, net, self._result(output="y", cost=10), 0)
        replaced = registry.consider(p, net, self._result(output="x", cost=1), 0)
        self.assertFalse(replaced)

    def test_loops_recorded_from_iterations(self):
        registry = ChampionRegistry()
        p = self._problem()
        net = _identity_network("n1")
        registry.consider(p, net, self._result(iters=3), 0)
        self.assertEqual(registry.get("p").loops, 3)

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ChampionRegistry()
            net = _identity_network("champ")
            registry.consider(self._problem(), net, self._result(), 0)
            path = Path(tmp) / "champs.json"
            registry.save(path)

            loaded = ChampionRegistry.load(path)
            self.assertEqual(len(loaded), 1)
            mn = loaded.get("p")
            self.assertEqual(mn.problem_id, "p")
            self.assertEqual(mn.loops, 1)
            self.assertEqual(mn.apply("abc"), "abc")

    def test_missing_file_returns_empty(self):
        registry = ChampionRegistry.load("/nonexistent/path/champs.json")
        self.assertEqual(len(registry), 0)

    def test_invalid_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("not json", encoding="utf-8")
            registry = ChampionRegistry.load(path)
            self.assertEqual(len(registry), 0)

    def test_depth_cap_strips_deeply_nested_model_nodes(self):
        # Build a champion network that already contains a ModelNode that
        # itself contains another ModelNode.
        inner = ModelNode(
            problem_id="inner",
            loops=1,
            accuracy=1.0,
            cost=1,
            network=_identity_network("inner").to_dict(),
        )
        middle = Network(
            name="middle",
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[],
            merger=Merger("take_first", ""),
            delegators=[inner],
            head=Node("", "$0", "$0"),
            max_iters=1,
        )
        middle_node = ModelNode(
            problem_id="middle",
            loops=1,
            accuracy=1.0,
            cost=1,
            network=middle.to_dict(),
        )
        outer = Network(
            name="outer",
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[],
            merger=Merger("take_first", ""),
            delegators=[middle_node],
            head=Node("", "$0", "$0"),
            max_iters=1,
        )

        champion = make_model_node(outer, "p", loops=1, accuracy=1.0, cost=1)
        rebuilt = Network.from_dict(champion.network)

        # The middle ModelNode at depth 1 is kept.
        self.assertIsInstance(rebuilt.delegators[0], ModelNode)
        middle_rebuilt = Network.from_dict(rebuilt.delegators[0].network)
        # The inner ModelNode at depth 2 became an identity node.
        self.assertIsInstance(middle_rebuilt.delegators[0], Node)
        self.assertEqual(middle_rebuilt.delegators[0].a, "")
        self.assertEqual(middle_rebuilt.delegators[0].b, "$0")

        # core_apply still terminates and behaves like identity.
        self.assertEqual(rebuilt.core_apply("abc"), "abc")

    def test_loops_clamped(self):
        net = _identity_network()
        mn = make_model_node(net, "p", loops=100, accuracy=1.0, cost=1)
        self.assertEqual(mn.loops, 16)
        mn2 = make_model_node(net, "p", loops=0, accuracy=1.0, cost=1)
        self.assertEqual(mn2.loops, 1)

    def test_plan_groups_deterministic_and_distinct(self):
        ids = ["a", "b", "c", "d", "e"]
        rng1 = random.Random(7)
        g1 = plan_groups(ids, rng1, 5, 2, 3)
        rng2 = random.Random(7)
        g2 = plan_groups(ids, rng2, 5, 2, 3)
        self.assertEqual(g1, g2)
        self.assertEqual(len(g1), 5)
        self.assertTrue(all(2 <= len(g) <= 3 for g in g1))
        self.assertEqual(len({tuple(g) for g in g1}), 5)

    def test_plan_groups_fewer_than_two_problems(self):
        self.assertEqual(plan_groups(["a"], random.Random(1), 5, 2, 3), [])

    def test_plan_groups_tiny_space_no_hang(self):
        ids = ["a", "b"]
        groups = plan_groups(ids, random.Random(1), 100, 2, 2)
        self.assertEqual(len(groups), 1)
        self.assertEqual(sorted(groups[0]), ["a", "b"])

    def test_consider_group_higher_agg_wins(self):
        registry = ChampionRegistry()
        registry.set_group_defs([["a", "b"]])
        net = _identity_network("n1")
        replaced = registry.consider_group(["a", "b"], net, 0.5, 10, 1, 0)
        self.assertTrue(replaced)
        replaced2 = registry.consider_group(["a", "b"], net, 0.7, 20, 1, 0)
        self.assertTrue(replaced2)
        self.assertAlmostEqual(registry.get_group(group_id(["a", "b"])).accuracy, 0.7)

    def test_consider_group_tie_breaks(self):
        registry = ChampionRegistry()
        registry.set_group_defs([["a", "b"]])
        net = _identity_network("n1")
        net.connectors = [IOConnector("il", "ol")]
        gid = group_id(["a", "b"])
        registry.consider_group(["a", "b"], net, 0.5, 20, 1, 0)
        # Equal agg, lower cost wins.
        replaced = registry.consider_group(["a", "b"], net, 0.5, 10, 1, 0)
        self.assertTrue(replaced)
        self.assertEqual(registry.get_group(gid).cost, 10)
        # Equal agg and cost, smaller element count wins.
        small = _identity_network("small")
        replaced2 = registry.consider_group(["a", "b"], small, 0.5, 10, 1, 0)
        self.assertTrue(replaced2)
        self.assertEqual(registry.get_group(gid).network["name"], "small")
        # Larger element count does not replace equal agg/cost champion.
        big = _identity_network("big")
        big.delegators = [Node("", "", "")]
        replaced_big = registry.consider_group(["a", "b"], big, 0.5, 10, 1, 0)
        self.assertFalse(replaced_big)

    def test_as_dict_v3_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ChampionRegistry()
            net = _identity_network("champ")
            registry.consider(Problem(id="p", input="x", output="y"), net, self._result(), 0)
            registry.set_group_defs([["a", "b"]])
            registry.consider_group(["a", "b"], net, 0.6, 5, 1, 0)
            d = registry.as_dict()
            self.assertEqual(d["version"], 3)
            self.assertIn("groups", d)
            self.assertIn("group_defs", d)
            path = Path(tmp) / "champs.json"
            registry.save(path)
            restored = ChampionRegistry.load(path)
            self.assertEqual(len(restored), 1)
            self.assertEqual(len(restored.group_nodes), 1)
            self.assertEqual(len(restored.group_defs), 1)

    def test_load_v2_without_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = {
                "version": 2,
                "champions": {
                    "p": make_model_node(
                        _identity_network("champ"), "p", loops=1, accuracy=1.0, cost=1
                    ).to_dict()
                },
            }
            path = Path(tmp) / "champs.json"
            path.write_text(json.dumps(d), encoding="utf-8")
            registry = ChampionRegistry.load(path)
            self.assertEqual(len(registry), 1)
            self.assertEqual(len(registry.group_nodes), 0)

    def test_nodes_includes_group_nodes(self):
        registry = ChampionRegistry()
        net = _identity_network("champ")
        registry.consider(Problem(id="p", input="x", output="y"), net, self._result(), 0)
        registry.consider_group(["a", "b"], net, 0.6, 5, 1, 0)
        self.assertEqual(len(registry.nodes), 2)


if __name__ == "__main__":
    unittest.main()
