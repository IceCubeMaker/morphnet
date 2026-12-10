"""Tests for morphnet.elements."""
import unittest

from morphnet.elements import (
    Delegator,
    IOConnector,
    Merger,
    ModelNode,
    Node,
    Splitter,
    element_from_dict,
)
from morphnet.model import Network


class TestNode(unittest.TestCase):
    def test_empty_a_always_true(self):
        n = Node(a="", b="yes", c="no")
        self.assertEqual(n.apply("anything"), "yes")
        self.assertEqual(n.apply(""), "yes")

    def test_conditional(self):
        n = Node(a="x", b="has-x", c="no-x")
        self.assertEqual(n.apply("abcxdef"), "has-x")
        self.assertEqual(n.apply("abcdef"), "no-x")

    def test_zero_substitution(self):
        n = Node(a="", b="pre-$0-suf", c="")
        self.assertEqual(n.apply("xy"), "pre-xy-suf")

    def test_zero_only_in_chosen_branch(self):
        n = Node(a="x", b="$0", c="no")
        self.assertEqual(n.apply("abcx"), "abcx")
        self.assertEqual(n.apply("abc"), "no")

    def test_size(self):
        self.assertEqual(Node("", "", "").size(), 1)


class TestSplitter(unittest.TestCase):
    def test_half(self):
        s = Splitter(0.5)
        self.assertEqual(s.split("abcd"), ("ab", "cd"))

    def test_zero(self):
        s = Splitter(0.0)
        self.assertEqual(s.split("abc"), ("", "abc"))

    def test_one(self):
        s = Splitter(1.0)
        self.assertEqual(s.split("abc"), ("abc", ""))

    def test_empty(self):
        s = Splitter(0.5)
        self.assertEqual(s.split(""), ("", ""))

    def test_size(self):
        self.assertEqual(Splitter(0.3).size(), 1)


class TestIOConnector(unittest.TestCase):
    def test_both_non_empty(self):
        c = IOConnector("il", "ol")
        self.assertEqual(c.connect({"il": "a", "ir": "", "ol": "b", "or": ""}), ("a", "b"))

    def test_missing_input(self):
        c = IOConnector("il", "ol")
        self.assertIsNone(c.connect({"il": "", "ol": "b"}))

    def test_missing_output(self):
        c = IOConnector("il", "ol")
        self.assertIsNone(c.connect({"il": "a", "ol": ""}))


class TestMerger(unittest.TestCase):
    def test_concat_b(self):
        m = Merger("concat_b", "-")
        self.assertEqual(m.merge([("a", "x"), ("b", "y")], {}), "x-y")

    def test_interleave(self):
        m = Merger("interleave", "")
        self.assertEqual(m.merge([("a", "ab"), ("c", "cd")], {}), "acbd")

    def test_interleave_with_sep(self):
        m = Merger("interleave", "-")
        self.assertEqual(m.merge([("a", "ab"), ("c", "cd")], {}), "a-c-b-d")

    def test_take_first(self):
        m = Merger("take_first", "")
        self.assertEqual(m.merge([("a", "x"), ("b", "y")], {}), "x")

    def test_take_longest(self):
        m = Merger("take_longest", "")
        self.assertEqual(m.merge([("a", "short"), ("b", "longer")], {}), "longer")

    def test_empty_bonds_fallback(self):
        m = Merger("concat_b", "", fallback_slot="ir")
        self.assertEqual(m.merge([], {"il": "left", "ir": "right"}), "right")


class TestDelegator(unittest.TestCase):
    def test_routing_then(self):
        d = Delegator(a="x", then_branch=Node("", "yes", ""), else_branch=Node("", "no", ""))
        self.assertEqual(d.apply("abcx"), "yes")

    def test_routing_else(self):
        d = Delegator(a="x", then_branch=Node("", "yes", ""), else_branch=Node("", "no", ""))
        self.assertEqual(d.apply("abc"), "no")

    def test_nested_size(self):
        inner = Delegator(a="y", then_branch=Node("", "a", ""), else_branch=Node("", "b", ""))
        outer = Delegator(a="x", then_branch=inner, else_branch=Node("", "c", ""))
        self.assertEqual(outer.size(), 5)


class TestModelNode(unittest.TestCase):
    def _identity_network(self, name: str = "id") -> Network:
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

    def test_apply_loops(self):
        net = self._identity_network()
        mn = ModelNode(problem_id="p", loops=3, accuracy=1.0, cost=5, network=net.to_dict())
        self.assertEqual(mn.apply("hi"), "hi")

    def test_apply_loops_at_least_once(self):
        net = self._identity_network()
        mn = ModelNode(problem_id="p", loops=0, accuracy=1.0, cost=5, network=net.to_dict())
        self.assertEqual(mn.apply("hi"), "hi")

    def test_size_counts_sub_nodes(self):
        inner = ModelNode(
            problem_id="inner",
            loops=1,
            accuracy=1.0,
            cost=1,
            network=self._identity_network("inner").to_dict(),
        )
        outer = Network(
            name="outer",
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[],
            merger=Merger("take_first", ""),
            delegators=[inner],
            head=Node("", "", ""),
            max_iters=1,
        )
        mn = ModelNode(problem_id="p", loops=1, accuracy=1.0, cost=1, network=outer.to_dict())
        # inner element_count = 2 splitters + 0 connectors + 1 merger + core_size(1) = 4
        # inner.size() = 1 + min(4, MAX_NODE_SIZE) = 5
        # outer element_count = 2 + 0 + 1 + inner.size() + head.size() = 2 + 1 + 5 + 1 = 9
        # mn.size() = 1 + min(9, MAX_NODE_SIZE) = 10
        self.assertEqual(mn.size(), 10)
        self.assertGreater(mn.size(), inner.size())

    def test_round_trip(self):
        net = self._identity_network()
        mn = ModelNode(problem_id="p", loops=2, accuracy=0.9, cost=10, network=net.to_dict())
        d = mn.to_dict()
        mn2 = ModelNode.from_dict(d)
        self.assertEqual(mn2.problem_id, "p")
        self.assertEqual(mn2.loops, 2)
        self.assertEqual(mn2.apply("abc"), "abc")

    def test_element_from_dict(self):
        net = self._identity_network()
        mn = ModelNode(problem_id="p", loops=1, accuracy=1.0, cost=1, network=net.to_dict())
        d = mn.to_dict()
        el = element_from_dict(d)
        self.assertIsInstance(el, ModelNode)
        self.assertEqual(el.apply("x"), "x")

    def test_nested_inside_delegator(self):
        net = self._identity_network()
        mn = ModelNode(problem_id="p", loops=1, accuracy=1.0, cost=1, network=net.to_dict())
        d = Delegator(a="x", then_branch=mn, else_branch=Node("", "no", ""))
        self.assertEqual(d.apply("abcx"), "abcx")
        self.assertEqual(d.apply("abc"), "no")

    def test_members_round_trip(self):
        net = self._identity_network()
        mn = ModelNode(
            problem_id="g",
            loops=1,
            accuracy=1.0,
            cost=1,
            network=net.to_dict(),
            members=("a", "b"),
        )
        d = mn.to_dict()
        mn2 = ModelNode.from_dict(d)
        self.assertEqual(mn2.members, ("a", "b"))

    def test_old_json_without_members_loads_empty(self):
        net = self._identity_network()
        mn = ModelNode(problem_id="p", loops=1, accuracy=1.0, cost=1, network=net.to_dict())
        d = mn.to_dict()
        d.pop("members", None)
        mn2 = ModelNode.from_dict(d)
        self.assertEqual(mn2.members, ())


if __name__ == "__main__":
    unittest.main()
