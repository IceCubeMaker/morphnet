"""Tests for morphnet.scoring."""
import unittest

from morphnet.model import SolveResult
from morphnet.problems import Problem
from morphnet.scoring import (
    compactness_score,
    model_score,
    problem_reward,
    similarity,
    speed_score,
)


class TestScoring(unittest.TestCase):
    def test_similarity_identity(self):
        self.assertEqual(similarity("abc", "abc"), 1.0)
        self.assertEqual(similarity("", ""), 1.0)

    def test_similarity_bounds(self):
        self.assertGreaterEqual(similarity("a", "b"), 0.0)
        self.assertLessEqual(similarity("a", "b"), 1.0)

    def test_speed_decreasing(self):
        s1 = speed_score(10)
        s2 = speed_score(100)
        self.assertGreater(s1, s2)
        self.assertGreater(speed_score(1), 0.0)
        self.assertLessEqual(speed_score(1), 1.0)

    def test_compactness_values(self):
        self.assertAlmostEqual(compactness_score(0), 1.0)
        self.assertAlmostEqual(compactness_score(60), 0.5)
        self.assertAlmostEqual(compactness_score(120), 1.0 / 3.0)

    def test_compactness_decreasing(self):
        self.assertGreater(compactness_score(10), compactness_score(50))
        self.assertGreater(compactness_score(50), compactness_score(100))
        self.assertGreaterEqual(compactness_score(-5), 1.0)

    def test_problem_reward_threshold(self):
        self.assertEqual(problem_reward(0.4), 0.0)
        self.assertEqual(problem_reward(0.5), 0.25)
        self.assertEqual(problem_reward(1.0), 1.0)

    def test_model_score_is_speed_times_compactness_times_accuracy(self):
        problem = Problem(id="t", input="a", output="b")
        result = SolveResult(output="b", iterations=1, cost=10)
        score = model_score(result, problem, elements=10)
        # speed_score(10) = 8/9, compactness_score(10) = 6/7, acc = 1.0
        self.assertAlmostEqual(score, (8.0 / 9.0) * (6.0 / 7.0), places=6)

    def test_element_count_influences_model_score(self):
        problem = Problem(id="t", input="a", output="b")
        result = SolveResult(output="b", iterations=1, cost=10)
        small = model_score(result, problem, elements=10)
        large = model_score(result, problem, elements=100)
        self.assertGreater(small, large)
        self.assertAlmostEqual(small, (8.0 / 9.0) * (6.0 / 7.0), places=6)
        self.assertAlmostEqual(large, (8.0 / 9.0) * (6.0 / 16.0), places=6)

    def test_ordering_unchanged_for_equal_cost_and_elements(self):
        problem = Problem(id="t", input="a", output="b")
        r1 = SolveResult(output="b", iterations=1, cost=10)
        r2 = SolveResult(output="c", iterations=1, cost=10)
        # higher accuracy should still score higher when cost and elements are equal
        self.assertGreater(
            model_score(r1, problem, elements=10),
            model_score(r2, problem, elements=10),
        )


if __name__ == "__main__":
    unittest.main()
