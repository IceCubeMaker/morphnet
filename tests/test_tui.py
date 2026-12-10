"""Tests for morphnet.tui."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.problems import Problem, ProblemSet
from morphnet import tui as tui_module
from morphnet.tui import TUIApp
from morphnet.tui import widgets as W


class TestTUISigint(unittest.TestCase):
    def _demo_problems(self) -> ProblemSet:
        return ProblemSet(
            [
                Problem(id="greet", input="hello", output="hi"),
                Problem(id="ab", input="ab", output="ba"),
            ]
        )

    def test_sigint_handler_sets_stop_event_and_flag(self):
        problems = self._demo_problems()
        cfg = Config(population=10, generations=1, max_iters=1, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(problems, cfg, out_dir=Path(tmp) / "run")
            app = TUIApp(trainer)
            handler = app.trainer  # placeholder; real handler is installed by train_tui
            # The handler is private to train_tui; exercise it via a direct call
            # of the same factory function used internally.
            from morphnet.tui import _make_sigint_handler

            h = _make_sigint_handler(app)
            h(0, None)
            self.assertTrue(app.stop_event.is_set())
            self.assertTrue(tui_module.interrupted)


class TestWidgets(unittest.TestCase):
    def test_sparkline_empty(self):
        self.assertEqual(W.sparkline([], 10), "")

    def test_sparkline_single_value(self):
        s = W.sparkline([5.0], 8)
        self.assertEqual(len(s), 8)
        self.assertEqual(s, s[0] * 8)

    def test_sparkline_all_equal(self):
        s = W.sparkline([3.0, 3.0, 3.0], 10)
        self.assertEqual(len(s), 10)
        self.assertEqual(s, s[0] * 10)

    def test_sparkline_monotonic(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        s = W.sparkline(values, len(values))
        self.assertEqual(len(s), len(values))
        order = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"]
        self.assertLess(order.index(s[0]), order.index(s[-1]))

    def test_sparkline_length(self):
        for width in (1, 5, 20, 100):
            s = W.sparkline([0.0, 0.5, 1.0], width)
            self.assertEqual(len(s), width)

    def test_sparkline_ascii_fallback(self):
        with mock.patch(
            "morphnet.tui.widgets.locale.getpreferredencoding", return_value="ASCII"
        ):
            s = W.sparkline([0.0, 0.5, 1.0], 10)
            self.assertTrue(all(c in ".:-=+*#" for c in s))

    def test_bar_0_percent(self):
        self.assertEqual(W.bar(0.0, 10, "#", "."), "..........")

    def test_bar_50_percent(self):
        self.assertEqual(W.bar(0.5, 10, "#", "."), "#####.....")

    def test_bar_100_percent(self):
        self.assertEqual(W.bar(1.0, 10, "#", "."), "##########")

    def test_bar_clamping(self):
        self.assertEqual(W.bar(-0.5, 5, "#", "."), ".....")
        self.assertEqual(W.bar(1.5, 5, "#", "."), "#####")

    def test_bar_unicode(self):
        self.assertEqual(W.bar(0.5, 4, "█", "░"), "██░░")

    def test_truncate_short_text(self):
        self.assertEqual(W.truncate("hello", 10), "hello")

    def test_truncate_long_text(self):
        s = W.truncate("hello world", 8)
        self.assertEqual(len(s), 8)
        self.assertTrue(s.endswith("…"))

    def test_truncate_ascii_fallback(self):
        with mock.patch(
            "morphnet.tui.widgets.locale.getpreferredencoding", return_value="ASCII"
        ):
            s = W.truncate("hello world", 8)
            self.assertEqual(s, "hello w.")

    def test_fmt_time_seconds(self):
        self.assertEqual(W.fmt_time(23), "00:23")

    def test_fmt_time_minutes(self):
        self.assertEqual(W.fmt_time(83), "01:23")

    def test_fmt_time_hours(self):
        self.assertEqual(W.fmt_time(3661), "01:01:01")

    def test_fmt_pct(self):
        self.assertEqual(W.fmt_pct(0.0), "  0%")
        self.assertEqual(W.fmt_pct(0.5), " 50%")
        self.assertEqual(W.fmt_pct(1.0), "100%")

    def test_table_alignment(self):
        headers = ["name", "score"]
        rows = [["alice", "12"], ["bob", "7"]]
        widths = [5, 5]
        aligns = ["l", "r"]
        lines = W.table(headers, rows, widths, aligns)
        self.assertEqual(lines[0], "name  score")
        self.assertEqual(lines[1], "alice    12")
        self.assertEqual(lines[2], "bob       7")


if __name__ == "__main__":
    unittest.main()
