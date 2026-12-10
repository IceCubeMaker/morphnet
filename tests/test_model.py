"""Tests for morphnet.model.Network."""
import random
import unittest

from morphnet.elements import IOConnector, Merger, ModelNode, Node, Splitter
from morphnet.model import Network, SolveResult


class TestNetwork(unittest.TestCase):
    def _simple_net(self, head: Node) -> Network:
        return Network(
            name="test",
            split_in=Splitter(0.5),
            split_out=Splitter(0.5),
            connectors=[IOConnector("il", "ol")],
            merger=Merger("take_first", ""),
            delegators=[],
            head=head,
            max_iters=2,
        )

    def test_cost_positive(self):
        net = self._simple_net(Node("", "out", ""))
        r = net.solve("abc")
        self.assertGreater(r.cost, 0)

    def test_iterations_when_no_match(self):
        net = self._simple_net(Node("", "x", ""))
        r = net.solve("abc", target="y")
        self.assertEqual(r.iterations, net.max_iters + 1)

    def test_early_break_on_match(self):
        net = self._simple_net(Node("", "hi", ""))
        r = net.solve("abc", target="hi")
        self.assertEqual(r.iterations, 1)

    def test_cost_grows_with_elements(self):
        net1 = self._simple_net(Node("", "x", ""))
        net2 = self._simple_net(Node("", "x", ""))
        net2.delegators = [Node("", "d", "")]
        self.assertGreater(net2.solve("a").cost, net1.solve("a").cost)

    def test_determinism(self):
        net = self._simple_net(Node("", "$0", ""))
        self.assertEqual(net.solve("abc"), net.solve("abc"))

    def test_solve_result_equality(self):
        a = SolveResult("x", 1, 5)
        b = SolveResult("x", 1, 5)
        self.assertEqual(a, b)

    def test_element_count(self):
        net = self._simple_net(Node("", "x", ""))
        # 2 splitters + 1 connector + 1 merger + 0 delegators + 1 head = 5
        self.assertEqual(net.element_count(), 5)

    def test_core_apply_and_size(self):
        net = self._simple_net(Node("", "x", ""))
        net.delegators = [Node("", "d", "")]
        self.assertEqual(net.core_apply("abc"), "x")
        self.assertEqual(net.core_size(), 2)

    def test_negative_max_iters_clamped(self):
        net = self._simple_net(Node("", "out", ""))
        net.max_iters = -1
        r = net.solve("abc")
        self.assertEqual(r.iterations, 1)
        self.assertIn("out", r.output)

    def test_serialization_roundtrip(self):
        rng = random.Random(42)
        for _ in range(100):
            from morphnet.evolve import Config, random_network
            cfg = Config(seed=rng.randint(0, 1 << 30))
            net = random_network(rng, cfg)
            d = net.to_dict()
            net2 = Network.from_dict(d)
            self.assertEqual(net.to_dict(), net2.to_dict())
            for p in ["abc", "", "x" * 10]:
                self.assertEqual(net.solve(p), net2.solve(p))

    def test_deeply_nested_model_node_size_capped(self):
        # Build a 12-deep chain of ModelNodes by hand from dicts.
        from morphnet.elements import MAX_NODE_SIZE

        inner = self._simple_net(Node("", "x", ""))
        node = None
        for _ in range(12):
            node = ModelNode(
                problem_id="p",
                loops=1,
                accuracy=1.0,
                cost=1,
                network=inner.to_dict(),
            )
            inner = self._simple_net(Node("", "$0", "$0"))
            inner.delegators = [node]
        self.assertLessEqual(inner.element_count(), MAX_NODE_SIZE)
        self.assertGreaterEqual(inner.element_count(), 1)


if __name__ == "__main__":
    unittest.main()
