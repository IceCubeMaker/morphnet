"""Tests for morphnet.cli."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import random

from morphnet.cli import main
from morphnet.elements import Merger, Node, Splitter
from morphnet.evolve import Config, random_network
from morphnet.model import Network
from morphnet.registry import ChampionRegistry, make_model_node
from morphnet.store import save_population


def _run_cli(argv):
    from morphnet.cli import main

    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestCLI(unittest.TestCase):
    def test_demo_runs(self):
        saved = sys.stdout
        sys.stdout = io.StringIO()
        try:
            rc = main(["demo"])
        finally:
            sys.stdout = saved
        self.assertEqual(rc, 0)

    def test_solve_and_eval(self):
        rng = random.Random(123)
        net = random_network(rng, Config(max_iters=3))
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            problems_path = Path(tmp) / "problems.jsonl"
            problems_path.write_text(
                '{"id":"a","input":"hello","output":"hi"}\n', encoding="utf-8"
            )
            save_population(model_path, [net])

            out = io.StringIO()
            saved_stdout = sys.stdout
            saved_stderr = sys.stderr
            sys.stdout = out
            sys.stderr = io.StringIO()
            try:
                rc = main(["solve", "--model", str(model_path), "--input", "hello"])
            finally:
                sys.stdout = saved_stdout
                sys.stderr = saved_stderr
            self.assertEqual(rc, 0)

            out2 = io.StringIO()
            sys.stdout = out2
            sys.stderr = io.StringIO()
            try:
                rc = main(["eval", "--model", str(model_path), "--problems", str(problems_path)])
            finally:
                sys.stdout = saved_stdout
                sys.stderr = saved_stderr
            self.assertEqual(rc, 0)
            self.assertIn("a", out2.getvalue())

    def test_train_plain_no_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            rc, stdout, stderr = _run_cli(
                [
                    "train",
                    "--plain",
                    "--generations",
                    "2",
                    "--population",
                    "20",
                    "--out",
                    str(out),
                    "--no-resume",
                ]
            )
            self.assertEqual(rc, 0, stderr)
            self.assertIn("Saved problem nodes", stdout)
            self.assertTrue((out / "champions.json").exists())

    def test_train_uses_champions_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ChampionRegistry()
            net = Network(
                name="champ",
                split_in=Splitter(0.5),
                split_out=Splitter(0.5),
                connectors=[],
                merger=Merger("take_first", ""),
                delegators=[],
                head=Node("", "$0", "$0"),
                max_iters=1,
            )
            registry._champions["p1"] = make_model_node(net, "p1", loops=2, accuracy=1.0, cost=3)
            champions_path = Path(tmp) / "champions.json"
            registry.save(champions_path)

            out = Path(tmp) / "run"
            rc, stdout, stderr = _run_cli(
                [
                    "train",
                    "--plain",
                    "--generations",
                    "1",
                    "--population",
                    "20",
                    "--out",
                    str(out),
                    "--no-resume",
                    "--champions",
                    str(champions_path),
                ]
            )
            self.assertEqual(rc, 0, stderr)
            self.assertIn(str(champions_path), stdout)

    def test_train_resume_done_requires_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            rc, stdout, stderr = _run_cli(
                [
                    "train",
                    "--plain",
                    "--generations",
                    "1",
                    "--population",
                    "10",
                    "--out",
                    str(out),
                    "--no-resume",
                ]
            )
            self.assertEqual(rc, 0, stderr)
            meta_path = out / "meta.json"
            from morphnet.store import load_json, save_json

            meta = load_json(meta_path)
            meta["done"] = True
            save_json(meta_path, meta)

            # Resuming a "done" run should now work without --force
            rc2, _, stderr2 = _run_cli(
                [
                    "train",
                    "--plain",
                    "--generations",
                    "1",
                    "--population",
                    "10",
                    "--resume",
                    str(out),
                ]
            )
            self.assertEqual(rc2, 0, stderr2)
            # Should not show "already complete" message anymore
            self.assertNotIn("already complete", stderr2)

            # --force is still accepted (for problem set mismatch override)
            rc3, _, stderr3 = _run_cli(
                [
                    "train",
                    "--plain",
                    "--generations",
                    "1",
                    "--population",
                    "10",
                    "--resume",
                    str(out),
                    "--force",
                ]
            )
            self.assertEqual(rc3, 0, stderr3)

    def test_champions_subcommand(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ChampionRegistry()
            net = Network(
                name="champ",
                split_in=Splitter(0.5),
                split_out=Splitter(0.5),
                connectors=[],
                merger=Merger("take_first", ""),
                delegators=[],
                head=Node("", "$0", "$0"),
                max_iters=1,
            )
            registry._champions["p1"] = make_model_node(net, "p1", loops=2, accuracy=1.0, cost=3)
            path = Path(tmp) / "champions.json"
            registry.save(path)

            rc, stdout, stderr = _run_cli(["champions", "--file", str(path)])
            self.assertEqual(rc, 0, stderr)
            self.assertIn("p1", stdout)
            self.assertIn("champ", stdout)
            self.assertIn("Group", stdout)

            rc2, stdout2, stderr2 = _run_cli(["champions", "--file", str(path), "--json"])
            self.assertEqual(rc2, 0, stderr2)
            self.assertIn('"version": 3', stdout2)


if __name__ == "__main__":
    unittest.main()
