"""Tests for morphnet.problems identity and loading."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.generators import dedupe, make
from morphnet.problems import Problem, ProblemSet, problem_id


class TestProblemId(unittest.TestCase):
    def test_deterministic_and_distinct(self):
        self.assertEqual(problem_id("a", "b"), problem_id("a", "b"))
        self.assertNotEqual(problem_id("a", "b"), problem_id("a", "c"))
        self.assertNotEqual(problem_id("a", "b"), problem_id("c", "b"))


class TestProblemSetLoadFormats(unittest.TestCase):
    def test_load_json_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            path.write_text(
                '[{"id":"a","input":"x","output":"y"},'
                '{"id":"b","input":"u","output":"v"}]',
                encoding="utf-8",
            )
            ps = ProblemSet.load(path)
            self.assertEqual(len(ps), 2)
            self.assertEqual(ps[0].id, "a")
            self.assertEqual(ps[1].input, "u")

    def test_load_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            path.write_text(
                '{"id":"a","input":"x","output":"y"}\n'
                '{"id":"b","input":"u","output":"v"}\n',
                encoding="utf-8",
            )
            ps = ProblemSet.load(path)
            self.assertEqual(len(ps), 2)
            self.assertEqual(ps[0].id, "a")
            self.assertEqual(ps[1].input, "u")


class TestProblemSetLoad(unittest.TestCase):
    def test_duplicate_inputs_different_outputs_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            path.write_text(
                '{"id":"x","input":"a","output":"1"}\n'
                '{"id":"y","input":"a","output":"2"}\n',
                encoding="utf-8",
            )
            ps = ProblemSet.load(path)
            self.assertEqual(len(ps), 2)
            self.assertEqual(ps[0].input, ps[1].input)
            self.assertNotEqual(ps[0].output, ps[1].output)
            self.assertNotEqual(ps[0].id, ps[1].id)
            self.assertEqual(len(ps.best_acc_map()), 2)

    def test_duplicate_outputs_different_inputs_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            path.write_text(
                '{"id":"x","input":"x","output":"z"}\n'
                '{"id":"y","input":"y","output":"z"}\n',
                encoding="utf-8",
            )
            ps = ProblemSet.load(path)
            self.assertEqual(len(ps), 2)
            self.assertNotEqual(ps[0].input, ps[1].input)
            self.assertEqual(ps[0].output, ps[1].output)
            self.assertNotEqual(ps[0].id, ps[1].id)

    def test_missing_ids_are_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            path.write_text(
                '{"input":"a","output":"b"}\n{"input":"c","output":"d"}\n',
                encoding="utf-8",
            )
            ps1 = ProblemSet.load(path)
            ps2 = ProblemSet.load(path)
            self.assertEqual([p.id for p in ps1], [p.id for p in ps2])
            self.assertEqual(len({p.id for p in ps1}), 2)

    def test_duplicate_explicit_ids_are_suffixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.jsonl"
            path.write_text(
                '{"id":"dup","input":"a","output":"1"}\n'
                '{"id":"dup","input":"b","output":"2"}\n'
                '{"id":"dup","input":"c","output":"3"}\n',
                encoding="utf-8",
            )
            ps = ProblemSet.load(path)
            self.assertEqual(len(ps), 3)
            ids = [p.id for p in ps]
            self.assertEqual(ids, ["dup", "dup-2", "dup-3"])


class TestProblemSetAdd(unittest.TestCase):
    def test_add_uniques_ids(self):
        ps = ProblemSet()
        p1 = Problem(id="x", input="a", output="b")
        p2 = Problem(id="x", input="c", output="d")
        ps.add(p1)
        ps.add(p2)
        self.assertEqual([p.id for p in ps], ["x", "x-2"])


class TestGeneratorsDedupe(unittest.TestCase):
    def test_keeps_same_input_different_output(self):
        result = dedupe([make("a", "1"), make("a", "2")])
        self.assertEqual(len(result), 2)

    def test_keeps_same_output_different_input(self):
        result = dedupe([make("x", "z"), make("y", "z")])
        self.assertEqual(len(result), 2)

    def test_drops_exact_pair_duplicates(self):
        result = dedupe([make("a", "b"), make("a", "b")])
        self.assertEqual(len(result), 1)

    def test_make_id_matches_problem_id(self):
        p = make("a", "1")
        self.assertEqual(p.id, problem_id("a", "1"))


class TestEngineDuplicateIdentity(unittest.TestCase):
    def test_same_input_different_outputs_both_championed(self):
        problems = ProblemSet([
            Problem(id="p1", input="a", output="1"),
            Problem(id="p2", input="a", output="2"),
        ])
        cfg = Config(population=30, generations=3, max_iters=2, seed=7, inject_prob=1.0)
        trainer = Trainer(problems, cfg, out_dir="runs/test-identity")
        result = trainer.run()
        self.assertIn("p1", result.registry)
        self.assertIn("p2", result.registry)


if __name__ == "__main__":
    unittest.main()
