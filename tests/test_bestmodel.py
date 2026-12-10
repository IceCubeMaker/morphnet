"""Tests for best-overall model selection."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from morphnet.bestmodel import best_overall
from morphnet.elements import IOConnector, Merger, Node, Splitter
from morphnet.model import Network
from morphnet.problems import Problem, ProblemSet
from morphnet.store import save_json


class TestBestModel(unittest.TestCase):
    def _make_run_dir(self, problems, nets, config=None):
        d = Path(tempfile.mkdtemp())
        ps = ProblemSet()
        for p in problems:
            ps.add(p)
        ps.save(d / "problems.json")
        save_json(d / "best.json", [n.to_dict() for n in nets])
        save_json(d / "champions.json", {"version": 3, "champions": {}, "groups": {}, "group_defs": []})
        if config is not None:
            save_json(d / "config.json", config)
        save_json(d / "meta.json", {"generation": 1})
        return d

    def _net(self, name: str, head_b: str, extra_delegators: int = 0, max_iters: int = 0) -> Network:
        delegators = [Node(a="", b="$0", c="$0") for _ in range(extra_delegators)]
        return Network(
            name=name,
            split_in=Splitter(frac=0.5),
            split_out=Splitter(frac=0.5),
            connectors=[IOConnector("il", "ol")],
            merger=Merger(mode="take_first", sep="", fallback_slot="il"),
            delegators=delegators,
            head=Node(a="", b=head_b, c="$0"),
            max_iters=max_iters,
        )

    def test_picks_highest_mean_score(self):
        # Identity is closer to targets than a constant wrong answer.
        p1 = Problem(id="p1", input="hello", output="hellx")
        p2 = Problem(id="p2", input="abc", output="abd")
        identity = self._net("right", "$0")
        wrong = self._net("wrong", "XXXX")
        d = self._make_run_dir([p1, p2], [wrong, identity])
        bm = best_overall(d)
        self.assertEqual(bm.name, "right")
        self.assertGreater(bm.mean_score, 0.0)
        self.assertGreater(bm.mean_acc, 0.0)

    def test_tie_break_accuracy_then_size(self):
        p1 = Problem(id="p1", input="abc", output="abc")
        # Both perfectly correct, but one has fewer elements.
        big = self._net("big", "$0", extra_delegators=3)
        small = self._net("small", "$0", extra_delegators=0)
        d = self._make_run_dir([p1], [big, small])
        bm = best_overall(d)
        self.assertEqual(bm.name, "small")
        self.assertLess(bm.elements, big.element_count())

    def test_dedupes_identical_structures(self):
        p1 = Problem(id="p1", input="abc", output="abc")
        n1 = self._net("n1", "$0")
        n2 = self._net("n2", "$0")
        d = self._make_run_dir([p1], [n1, n2])
        bm = best_overall(d)
        self.assertEqual(bm.name, "n1")
        bm2 = best_overall(d)
        self.assertEqual(bm.mean_score, bm2.mean_score)

    def test_includes_champions_and_groups(self):
        from morphnet.registry import make_model_node
        # The identity-ish network returns the first half of the input.
        p1 = Problem(id="p1", input="abc", output="ab")
        best = self._net("best", "X")
        champ = self._net("champ", "$0")
        d = self._make_run_dir([p1], [best])
        save_json(d / "champions.json", {
            "version": 3,
            "champions": {
                "p1": make_model_node(champ, "p1", loops=1, accuracy=1.0, cost=5).to_dict()
            },
            "groups": {},
            "group_defs": [],
        })
        bm = best_overall(d)
        self.assertEqual(bm.name, "champ")
        self.assertEqual(bm.mean_acc, 1.0)

    def test_raises_on_empty_run(self):
        d = Path(tempfile.mkdtemp())
        save_json(d / "best.json", [])
        save_json(d / "champions.json", {"version": 3, "champions": {}, "groups": {}, "group_defs": []})
        save_json(d / "problems.json", [])
        with self.assertRaises(FileNotFoundError):
            best_overall(d)


if __name__ == "__main__":
    unittest.main()
