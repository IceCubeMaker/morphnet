"""Tests for durable checkpoints and true resume."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.problems import Problem, ProblemSet


class TestResume(unittest.TestCase):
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

    def test_run_two_generations_then_resume(self):
        problems = self._demo_problems()
        cfg = Config(population=20, generations=2, max_iters=2, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            t1 = Trainer(problems, cfg, out_dir=out)
            t1.run()

            t2 = Trainer(None, cfg, out_dir=out, resume=True)
            self.assertEqual(t2.start_generation, 2)
            self.assertGreater(len(t2.registry), 0)
            self.assertEqual(len(t2.problems), len(problems))
            self.assertEqual({p.id for p in t2.problems}, {p.id for p in problems})

            result = t2.run()
            self.assertEqual(result.generations[0].generation, 2)
            self.assertEqual(result.generation, 3)

    def test_should_stop_updates_meta_generation(self):
        problems = self._demo_problems()
        cfg = Config(population=20, generations=5, max_iters=2, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            t = Trainer(problems, cfg, out_dir=out)

            def should_stop() -> bool:
                return t.generation >= 1

            t.run(should_stop=should_stop)
            meta_path = out / "meta.json"
            self.assertTrue(meta_path.exists())
            from morphnet.store import load_json

            meta = load_json(meta_path)
            self.assertEqual(meta["generation"], 1)

    def test_interrupt_flag_set_on_keyboard_interrupt(self):
        problems = self._demo_problems()
        cfg = Config(population=20, generations=5, max_iters=2, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            t = Trainer(problems, cfg, out_dir=out)

            from morphnet.generation import GenerationRunner

            real_run = GenerationRunner.run
            calls = [0]

            def fake_run(self, gen, should_stop=None):
                calls[0] += 1
                if calls[0] == 1:
                    raise KeyboardInterrupt()
                return real_run(self, gen, should_stop)

            GenerationRunner.run = fake_run
            try:
                result = t.run()
            finally:
                GenerationRunner.run = real_run

            self.assertTrue(result.interrupted)
            self.assertEqual(result.generation, 0)
            self.assertTrue((out / "meta.json").exists())


if __name__ == "__main__":
    unittest.main()
