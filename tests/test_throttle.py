"""Tests for morphnet.throttle."""
from __future__ import annotations

import threading
import time
import unittest

from morphnet.throttle import Throttle


class TestThrottle(unittest.TestCase):
    def test_rate_clamping(self):
        t = Throttle(2.0)
        self.assertEqual(t.rate, 1.0)
        t.set_rate(-1.0)
        self.assertEqual(t.rate, 0.02)

    def test_step_at_full_rate_sleeps_nothing_and_does_not_accumulate(self):
        t = Throttle(1.0)
        total = 0.0
        t0 = time.perf_counter()
        for _ in range(10):
            total += t.step(0.001)
        dt = time.perf_counter() - t0
        self.assertEqual(total, 0.0)
        self.assertLess(dt, 0.005)

    def test_step_accumulates_debt_and_sleeps(self):
        t = Throttle(0.2)
        busy = 0.0003
        n = 200
        total_slept = 0.0
        for _ in range(n):
            total_slept += t.step(busy)
        # Expected total slept ~= n * busy * (1/0.2 - 1) = 200 * 0.0003 * 4 = 0.24 s
        self.assertGreaterEqual(total_slept, 0.15)
        self.assertLessEqual(total_slept, 0.40)

    def test_step_returns_slept_seconds(self):
        t = Throttle(0.5)
        slept = t.step(0.01)
        self.assertGreaterEqual(slept, 0.008)
        self.assertLessEqual(slept, 0.05)

    def test_step_aborts_when_stop_is_true(self):
        t = Throttle(0.5)
        t0 = time.perf_counter()
        slept = t.step(0.01, stop=lambda: True)
        dt = time.perf_counter() - t0
        self.assertEqual(slept, 0.0)
        self.assertLess(dt, 0.005)

    def test_pace_sleeps_remaining_time(self):
        t = Throttle(0.5)
        t0 = time.perf_counter()
        slept = t.pace(0.01)
        dt = time.perf_counter() - t0
        self.assertGreaterEqual(slept, 0.008)
        self.assertLessEqual(dt, 0.05)

    def test_pace_at_full_rate_returns_zero(self):
        t = Throttle(1.0)
        self.assertEqual(t.pace(0.01), 0.0)

    def test_pace_aborts_when_stop_is_true(self):
        t = Throttle(0.5)
        t0 = time.perf_counter()
        slept = t.pace(0.01, stop=lambda: True)
        dt = time.perf_counter() - t0
        self.assertEqual(slept, 0.0)
        self.assertLess(dt, 0.005)

    def test_adjust_clamps(self):
        t = Throttle(0.5)
        t.adjust(10.0)
        self.assertEqual(t.rate, 1.0)
        t.adjust(-10.0)
        self.assertEqual(t.rate, 0.02)

    def test_label(self):
        self.assertEqual(Throttle(0.5).label(), "50%")
        self.assertEqual(Throttle(1.0).label(), "100%")
        self.assertEqual(Throttle(0.02).label(), "2%")

    def test_concurrent_set_rate_and_step(self):
        t = Throttle(0.5)
        errors: list[Exception] = []

        def setter():
            try:
                for _ in range(50):
                    t.set_rate(0.1 + (_ % 9) * 0.1)
            except Exception as exc:
                errors.append(exc)

        def stepper():
            try:
                for _ in range(50):
                    t.step(0.0001)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=setter), threading.Thread(target=stepper)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
