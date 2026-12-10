"""Tests for morphnet.generators."""
from __future__ import annotations

import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path

from morphnet.generators import (
    PairsGenerator,
    ProblemGenerator,
    RandomGenerator,
    TransformGenerator,
    collect,
    dedupe,
    from_cartesian,
    from_pairs,
    from_transform,
    generate_from_file,
    load_generator,
    make,
    random_pairs,
    save_problems,
)
from morphnet.problems import Problem, ProblemSet


class TestMake(unittest.TestCase):
    def test_auto_id_is_deterministic(self):
        p1 = make("in", "out")
        p2 = make("in", "out")
        self.assertEqual(p1.id, p2.id)

    def test_auto_id_differs_for_different_pairs(self):
        p1 = make("in", "out1")
        p2 = make("in", "out2")
        self.assertNotEqual(p1.id, p2.id)

    def test_explicit_id_respected(self):
        p = make("in", "out", id="custom")
        self.assertEqual(p.id, "custom")

    def test_prefix_used(self):
        p = make("in", "out", prefix="x")
        self.assertTrue(p.id.startswith("x-"))


class TestFromPairs(unittest.TestCase):
    def test_contents(self):
        pairs = [("a", "b"), ["c", "d"]]
        probs = from_pairs(pairs)
        self.assertEqual(len(probs), 2)
        self.assertEqual(probs[0].input, "a")
        self.assertEqual(probs[0].output, "b")
        self.assertEqual(probs[1].input, "c")
        self.assertEqual(probs[1].output, "d")

    def test_malformed_raises(self):
        with self.assertRaises(ValueError):
            list(from_pairs([("a",)]))


class TestFromTransform(unittest.TestCase):
    def test_contents(self):
        probs = from_transform(str.upper, ["ab", "cd"])
        self.assertEqual(len(probs), 2)
        self.assertEqual(probs[0].output, "AB")
        self.assertEqual(probs[1].output, "CD")

    def test_error_message_contains_input(self):
        def fail(s):
            raise RuntimeError("boom")

        with self.assertRaises(ValueError) as ctx:
            from_transform(fail, ["bad"])
        self.assertIn("bad", str(ctx.exception))


class TestFromCartesian(unittest.TestCase):
    def test_contents(self):
        probs = from_cartesian(["a", "b"], ["1", "2"])
        self.assertEqual(len(probs), 4)
        pairs = [(p.input, p.output) for p in probs]
        self.assertEqual(
            pairs,
            [("a", "1"), ("a", "2"), ("b", "1"), ("b", "2")],
        )


class TestRandomPairs(unittest.TestCase):
    def test_deterministic_per_seed(self):
        p1 = random_pairs(random.Random(3), 10)
        p2 = random_pairs(random.Random(3), 10)
        self.assertEqual(
            [(p.input, p.output) for p in p1],
            [(p.input, p.output) for p in p2],
        )

    def test_length_bounds(self):
        probs = random_pairs(random.Random(1), 50, min_in=2, max_in=4, min_out=3, max_out=3)
        for p in probs:
            self.assertGreaterEqual(len(p.input), 2)
            self.assertLessEqual(len(p.input), 4)
            self.assertEqual(len(p.output), 3)

    def test_unique_inputs(self):
        probs = random_pairs(random.Random(2), 20, unique_inputs=True, min_in=1, max_in=1)
        inputs = [p.input for p in probs]
        self.assertEqual(len(inputs), len(set(inputs)))


class TestProblemGenerator(unittest.TestCase):
    class Doubler(ProblemGenerator):
        prefix = "dbl"

        def generate(self, rng, count=None):
            for s in ["a", "bb", "ccc"]:
                yield make(s, s + s, prefix=self.prefix)

    def test_build_returns_problemset(self):
        ps = self.Doubler().build(seed=0)
        self.assertIsInstance(ps, ProblemSet)
        self.assertEqual(len(ps), 3)


class TestCollect(unittest.TestCase):
    def test_normalizes_various_shapes(self):
        probs = collect([
            Problem(id="p", input="a", output="b"),
            {"id": "d", "input": "c", "output": "d"},
            ("e", "f"),
            None,
        ])
        self.assertEqual(len(probs), 3)
        self.assertEqual([p.input for p in probs], ["a", "c", "e"])


class TestDedupe(unittest.TestCase):
    def test_drops_duplicates(self):
        p1 = make("a", "b")
        p2 = make("a", "b")
        p3 = make("c", "d")
        result = dedupe([p1, p2, p3])
        self.assertEqual(len(result), 2)
        self.assertEqual([p.input for p in result], ["a", "c"])

    def test_renames_colliding_ids(self):
        p1 = make("a", "b", id="x")
        p2 = make("c", "d", id="x")
        result = dedupe([p1, p2])
        self.assertEqual(result[0].id, "x")
        self.assertEqual(result[1].id, "x-2")


class TestSaveProblems(unittest.TestCase):
    def test_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            save_problems(path, [make("a", "b")])
            save_problems(path, [make("c", "d")], append=True)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)


class TestLoadGenerator(unittest.TestCase):
    def test_generator_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen_obj.py"
            path.write_text(
                "from morphnet.generators import PairsGenerator\n"
                "GENERATOR = PairsGenerator([('a', 'b')])\n",
                encoding="utf-8",
            )
            gen = load_generator(path)
            probs = list(gen.build(seed=0))
            self.assertEqual(len(probs), 1)
            self.assertEqual(probs[0].input, "a")

    def test_callable_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen_call.py"
            path.write_text(
                "from morphnet.generators import make\n"
                "def generate(rng, count=None):\n"
                "    return [make('x', 'y')]\n",
                encoding="utf-8",
            )
            gen = load_generator(path)
            probs = list(gen.build(seed=0))
            self.assertEqual(probs[0].output, "y")

    def test_problems_iterable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen_iter.py"
            path.write_text(
                "from morphnet.generators import make\n"
                "PROBLEMS = [make('m', 'n')]\n",
                encoding="utf-8",
            )
            gen = load_generator(path)
            probs = list(gen.build(seed=0))
            self.assertEqual(probs[0].input, "m")

    def test_invalid_module_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen_none.py"
            path.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_generator(path)


class TestGenerateFromFile(unittest.TestCase):
    def test_writes_n_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "mod.py"
            mod.write_text(
                "from morphnet.generators import make\n"
                "def generate(rng, count=None):\n"
                "    return [make(str(i), str(i)) for i in range(count or 3)]\n",
                encoding="utf-8",
            )
            out = Path(tmp) / "out.jsonl"
            n = generate_from_file(mod, out, count=4)
            self.assertEqual(n, 4)
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 4)


def _run_cli(argv):
    from morphnet.cli import main

    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestCLIGen(unittest.TestCase):
    def test_random_writes_n_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p.jsonl"
            rc, stdout, stderr = _run_cli(["gen", "--random", "5", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("wrote 5 problems", stdout)
            self.assertEqual(stderr, "")
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 5)

    def test_module_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "mod.py"
            mod.write_text(
                "from morphnet.generators import make\n"
                "def generate(rng, count=None):\n"
                "    return [make('a', 'b')]\n",
                encoding="utf-8",
            )
            out = Path(tmp) / "out.jsonl"
            rc, stdout, stderr = _run_cli(["gen", "--module", str(mod), "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("wrote 1 problems", stdout)
            self.assertEqual(stderr, "")
            self.assertTrue(out.exists())

    def test_no_source_returns_2(self):
        rc, stdout, stderr = _run_cli(["gen", "--out", "x.jsonl"])
        self.assertEqual(rc, 2)
        self.assertEqual(stdout, "")
        self.assertIn("usage:", stderr)


if __name__ == "__main__":
    unittest.main()
