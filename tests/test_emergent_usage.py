"""Tests for emergent-node usage accounting and design properties."""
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
from morphnet.registry import ChampionRegistry, make_model_node


class TestEmergentUsage(unittest.TestCase):
    def _dummy_net(self, name: str = "n"):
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

    def test_update_usage_accumulates_and_ignores_unknown(self):
        reg = EmergentRegistry()
        p = reg.observe("a", "b", 10)
        reg.consider(p, self._dummy_net(), SolveResult(output="b", iterations=1, cost=1), 0.0, 1)
        reg.update_usage({p.id: 3, "unknown": 5})
        self.assertEqual(reg.uses[p.id], 3)
        self.assertNotIn("unknown", reg.uses)
        reg.update_usage({p.id: 2})
        self.assertEqual(reg.uses[p.id], 5)

    def test_weights_one_for_unused_and_grows_capped(self):
        reg = EmergentRegistry()
        p = reg.observe("a", "b", 10)
        reg.consider(p, self._dummy_net(), SolveResult(output="b", iterations=1, cost=1), 0.0, 1)
        self.assertEqual(reg.weights(), [1.0])
        reg.uses[p.id] = 10
        reg.usage_weight = 2.0
        self.assertEqual(reg.weights(), [21.0])
        reg.uses[p.id] = 100
        self.assertEqual(reg.weights(), [50.0])

    def test_sample_weighted_prefers_hot_node(self):
        reg = EmergentRegistry()
        cold_p = reg.observe("a", "b", 10)
        hot_p = reg.observe("x", "y", 10)
        reg.consider(cold_p, self._dummy_net("cold"), SolveResult(output="b", iterations=1, cost=1), 0.0, 1)
        reg.consider(hot_p, self._dummy_net("hot"), SolveResult(output="y", iterations=1, cost=1), 0.0, 1)
        reg.uses[hot_p.id] = 40
        reg.usage_weight = 1.0
        rng = random.Random(1)
        hot = 0
        cold = 0
        for _ in range(2000):
            node = reg.sample(rng)
            if node.problem_id == hot_p.id:
                hot += 1
            else:
                cold += 1
        self.assertGreater(hot, 3 * cold)

    def test_persistence_keeps_uses(self):
        reg = EmergentRegistry()
        p = reg.observe("a", "b", 10)
        reg.consider(p, self._dummy_net(), SolveResult(output="b", iterations=1, cost=1), 0.0, 1)
        reg.update_usage({p.id: 7})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "emergent.json"
            reg.save(path)
            loaded = EmergentRegistry.load(path)
            self.assertEqual(loaded.uses.get(p.id), 7)

    def test_weights_never_zero_or_negative(self):
        reg = EmergentRegistry()
        p = reg.observe("a", "b", 10)
        reg.consider(p, self._dummy_net(), SolveResult(output="b", iterations=1, cost=1), 0.0, 1)
        reg.usage_weight = -5.0
        self.assertEqual(reg.weights(), [1.0])

    def test_weights_negative_config_clamped_to_zero(self):
        cfg = Config.from_dict({"emergent_usage_weight": -3.0})
        self.assertEqual(cfg.emergent_usage_weight, 0.0)


class TestEmergentUsageSource(unittest.TestCase):
    def _dummy_net(self, name: str = "n"):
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

    def test_usage_counts_only_training_champions_not_emergent_nodes(self):
        """Emergent usage must reflect ModelNodes found in individual and group
        training champions, not ModelNodes nested inside other emergent nodes."""
        emergent = EmergentRegistry()
        ep = emergent.observe("em-in", "em-out", 10)
        emergent.consider(ep, self._dummy_net("em-net"), SolveResult(output="em-out", iterations=1, cost=1), 0.0, 1)
        em_node = emergent.nodes()[0]

        # Build an individual training champion that contains the emergent node.
        champ_net = self._dummy_net("champ")
        champ_net.delegators = [em_node]

        # Build a group training champion that does NOT contain the node.
        group_net = self._dummy_net("group")

        registry = ChampionRegistry()
        registry._champions["p1"] = make_model_node(champ_net, "p1", loops=1, accuracy=1.0, cost=1)
        registry._groups["grp-1"] = make_model_node(group_net, "grp-1", loops=1, accuracy=1.0, cost=1)

        problems = ProblemSet([Problem(id="p1", input="a", output="b")])
        cfg = Config()
        trainer = Trainer(problems, cfg)
        trainer.registry = registry
        trainer.emergent = emergent

        runner = __import__("morphnet.generation", fromlist=["GenerationRunner"]).GenerationRunner(trainer)
        runner._update_emergent_usage()

        self.assertEqual(emergent.uses.get(ep.id), 1)
        # An id not present in champions should not be counted.
        self.assertNotIn("missing", emergent.uses)


class TestEmergentUsageIntegration(unittest.TestCase):
    def test_usage_accumulates_over_longer_run(self):
        """10-gen run with full emergent sampling should produce hot nodes."""
        problems = ProblemSet(
            [
                Problem(id="p1", input="hello world", output="dlrow olleh"),
                Problem(id="p2", input="abc def", output="fed cba"),
                Problem(id="p3", input="12345", output="54321"),
                Problem(id="p4", input="test string", output="gnirts tset"),
                Problem(id="p5", input="morphnet", output="tenhproM"),
            ]
        )
        cfg = Config(
            population=80,
            generations=10,
            max_iters=3,
            seed=1,
            inject_prob=0.5,
            emergent_sample_rate=1.0,
            emergent_usage_weight=1.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(problems, cfg, out_dir=Path(tmp) / "run")
            trainer.run()
            uses = trainer.emergent.uses
            self.assertTrue(uses, "expected non-zero emergent usage counts")
            max_uses = max(uses.values())
            self.assertGreater(
                max_uses, 2, f"expected at least one use count > 2, got {max_uses}"
            )


if __name__ == "__main__":
    unittest.main()
