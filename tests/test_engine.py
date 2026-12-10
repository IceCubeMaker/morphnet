"""Tests for morphnet.engine.Trainer."""
import tempfile
import unittest
from pathlib import Path

from morphnet.elements import ModelNode
from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.model import Network
from morphnet.problems import Problem, ProblemSet
from morphnet.registry import ChampionRegistry


class TestEngine(unittest.TestCase):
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

    def test_three_generation_run_completes(self):
        problems = self._demo_problems()
        cfg = Config(population=20, generations=3, max_iters=2, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(problems, cfg, out_dir=Path(tmp) / "run")
            result = trainer.run()
            self.assertEqual(len(result.generations), cfg.generations)
            self.assertGreater(len(result.champions), 0)
            for p in problems:
                self.assertGreater(p.evals, 0)
            self.assertLessEqual(len(result.registry), len(problems))

    def test_determinism(self):
        problems = self._demo_problems()
        cfg = Config(population=20, generations=3, max_iters=2, seed=99)
        with tempfile.TemporaryDirectory() as tmp:
            r1 = Trainer(problems, cfg, out_dir=Path(tmp) / "run1").run()
            problems2 = self._demo_problems()
            r2 = Trainer(problems2, cfg, out_dir=Path(tmp) / "run2").run()
            self.assertEqual(
                [s.best_score for s in r1.generations],
                [s.best_score for s in r2.generations],
            )

    def test_champions_json_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = self._demo_problems()
            cfg = Config(population=20, generations=3, max_iters=2, seed=7)
            out = Path(tmp) / "run"
            trainer = Trainer(problems, cfg, out_dir=out)
            trainer.run()
            self.assertTrue((out / "champions.json").exists())

    def test_champion_stats_populated(self):
        problems = self._demo_problems()
        cfg = Config(population=20, generations=2, max_iters=2, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(problems, cfg, out_dir=Path(tmp) / "run")
            result = trainer.run()
        for stats in result.generations:
            for row in stats.champion_stats:
                self.assertEqual(len(row), 5)
                pid, name, acc, cost, loops = row
                self.assertIsInstance(pid, str)
                self.assertIsInstance(name, str)

    def test_group_champions_created(self):
        problems = self._demo_problems()
        cfg = Config(
            population=30,
            generations=3,
            max_iters=2,
            seed=7,
            group_count=6,
            group_min_size=2,
            group_max_size=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            trainer = Trainer(problems, cfg, out_dir=out)
            result = trainer.run()
            self.assertGreater(len(result.registry.group_nodes), 0)
            self.assertGreater(len(result.groups), 0)
            for stats in result.generations:
                for row in stats.group_stats:
                    self.assertEqual(len(row), 5)
                    gid, size, agg, model_name, total_cost = row
                    self.assertIsInstance(gid, str)
                    self.assertIsInstance(model_name, str)
                    self.assertGreaterEqual(size, 2)
            for net in result.groups.values():
                self.assertIsInstance(net, Network)

    def test_resume_loads_champions(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = self._demo_problems()
            cfg = Config(population=30, generations=2, max_iters=2, seed=11, inject_prob=1.0)
            out = Path(tmp) / "run"
            t1 = Trainer(problems, cfg, out_dir=out)
            t1.run()
            self.assertGreater(len(t1.registry), 0)

            # Second trainer on the same directory should load the saved registry.
            problems2 = self._demo_problems()
            t2 = Trainer(problems2, cfg, out_dir=out, resume=True)
            self.assertGreater(len(t2.registry), 0)

            # Generation-0 population should contain at least one ModelNode
            # because inject_prob=1.0 and registry is non-empty.
            has_model_node = any(
                any(isinstance(d, ModelNode) for d in net.delegators)
                or isinstance(net.head, ModelNode)
                for net in t2.population
            )
            self.assertTrue(has_model_node)


if __name__ == "__main__":
    unittest.main()
