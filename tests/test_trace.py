"""Tests for Network.solve trace output."""
from __future__ import annotations

import unittest

from morphnet.elements import Delegator, IOConnector, Merger, ModelNode, Node, Splitter
from morphnet.model import Network, SolveStep


class TestTrace(unittest.TestCase):
    def _make_network(self, max_iters: int = 0) -> Network:
        return Network(
            name="test",
            split_in=Splitter(frac=0.5),
            split_out=Splitter(frac=0.5),
            connectors=[IOConnector("il", "ol"), IOConnector("ir", "or")],
            merger=Merger(mode="concat_b", sep=""),
            delegators=[
                Delegator(
                    a="x",
                    then_branch=Node(a="", b="$0", c="$0"),
                    else_branch=Node(a="", b="$0", c="$0"),
                )
            ],
            head=Node(a="a", b="$0", c="zz"),
            max_iters=max_iters,
        )

    def test_trace_stages_present(self):
        net = self._make_network()
        trace: list[SolveStep] = []
        net.solve("abc", trace=trace)
        stages = [s.stage for s in trace]
        self.assertIn("split_in", stages)
        self.assertIn("split_out", stages)
        self.assertIn("io", stages)
        self.assertIn("merge", stages)
        self.assertIn("delegator", stages)
        self.assertIn("head", stages)

    def test_iteration_ordering(self):
        net = self._make_network(max_iters=1)
        trace: list[SolveStep] = []
        net.solve("abc", trace=trace)
        iterations = [s.iteration for s in trace]
        self.assertEqual(iterations, sorted(iterations))
        self.assertIn(1, iterations)
        self.assertIn(2, iterations)

    def test_chaining_within_iteration(self):
        net = self._make_network()
        trace: list[SolveStep] = []
        net.solve("abc", trace=trace)
        by_iter: dict[int, list[SolveStep]] = {}
        for s in trace:
            by_iter.setdefault(s.iteration, []).append(s)
        for steps in by_iter.values():
            # The merge→delegator→head pipeline chains on the working string.
            pipeline = [s for s in steps if s.stage in ("merge", "delegator", "head")]
            for prev, cur in zip(pipeline, pipeline[1:]):
                self.assertEqual(prev.after, cur.before)
            feedback = [s for s in steps if s.stage == "feedback"]
            for fb in feedback:
                self.assertEqual(fb.before, fb.after)

    def test_trace_does_not_change_result(self):
        net = self._make_network(max_iters=2)
        r1 = net.solve("abc")
        trace: list[SolveStep] = []
        r2 = net.solve("abc", trace=trace)
        self.assertEqual(r1.output, r2.output)
        self.assertEqual(r1.iterations, r2.iterations)
        self.assertEqual(r1.cost, r2.cost)

    def test_feedback_stage(self):
        net = self._make_network(max_iters=1)
        trace: list[SolveStep] = []
        net.solve("abc", trace=trace)
        feedback = [s for s in trace if s.stage == "feedback"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0].before, feedback[0].after)
        self.assertEqual(feedback[0].detail, "sent back into the network")

    def test_node_describe(self):
        n = Node(a="ab", b="ba", c="zz")
        self.assertEqual(n.describe(), "if 'ab' in s then 'ba' else 'zz'")
        n2 = Node(a="", b="pre-$0", c="post")
        self.assertIn("$0", n2.describe())

    def test_delegator_describe(self):
        d = Delegator(
            a="x",
            then_branch=Node(a="", b="$0", c="$0"),
            else_branch=Node(a="", b="$0", c="$0"),
        )
        desc = d.describe()
        self.assertTrue(desc.startswith("if 'x' in s then"))
        self.assertIn("else", desc)

    def test_delegator_describe_truncation(self):
        deep = Node(a="", b="$0", c="$0")
        for _ in range(10):
            deep = Delegator(a="a", then_branch=deep, else_branch=Node(a="", b="$0", c="$0"))
        self.assertLessEqual(len(deep.describe()), 80)

    def test_delegator_chosen(self):
        d = Delegator(
            a="ab",
            then_branch=Node(a="", b="THEN", c=""),
            else_branch=Node(a="", b="ELSE", c=""),
        )
        label, desc = d.chosen("abc")
        self.assertEqual(label, "then")
        self.assertIn("THEN", desc)
        label2, desc2 = d.chosen("xyz")
        self.assertEqual(label2, "else")
        self.assertIn("ELSE", desc2)

    def test_model_node_describe(self):
        net = Network(
            name="inner",
            split_in=Splitter(frac=0.5),
            split_out=Splitter(frac=0.5),
            connectors=[],
            merger=Merger(mode="take_first", sep="", fallback_slot="il"),
            delegators=[],
            head=Node(a="", b="$0", c="$0"),
            max_iters=0,
        )
        mn = ModelNode(
            problem_id="p-abc",
            loops=2,
            accuracy=0.75,
            cost=10,
            network=net.to_dict(),
        )
        desc = mn.describe()
        self.assertIn("p-abc", desc)
        self.assertIn("loops=2", desc)
        self.assertIn("0.750", desc)


if __name__ == "__main__":
    unittest.main()
