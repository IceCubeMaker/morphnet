"""Adjustable training-speed throttle: duty-cycle CPU limiter."""
from __future__ import annotations

import threading
import time

__all__ = ["Throttle"]


class Throttle:
    """Duty-cycle CPU limiter for training runs.

    At rate ``r`` the trainer sleeps ``busy * (1/r - 1)`` after a work unit
    that took ``busy`` seconds.  Wall time therefore scales by ``1/r`` while
    the CPU share stays approximately ``r``.

    ``rate == 1.0`` means no sleep at all (zero overhead).  The rate can be
    read and written safely from another thread at any time.
    """

    MIN_RATE = 0.02
    MAX_RATE = 1.0
    STEP = 0.05

    def __init__(self, rate: float = 1.0) -> None:
        self._lock = threading.Lock()
        self._rate = self._clamp(rate)
        self._debt = 0.0

    @staticmethod
    def _clamp(rate: float) -> float:
        return max(Throttle.MIN_RATE, min(Throttle.MAX_RATE, float(rate)))

    @property
    def rate(self) -> float:
        with self._lock:
            return self._rate

    def set_rate(self, rate: float) -> float:
        """Clamp to [MIN_RATE, MAX_RATE], store, and return the new rate."""
        new_rate = self._clamp(rate)
        with self._lock:
            self._rate = new_rate
            return self._rate

    def adjust(self, delta: float) -> float:
        """Change the rate by ``delta`` (clamped) and return the new rate."""
        return self.set_rate(self.rate + delta)

    def step(self, busy: float, stop=None) -> float:
        """Accumulate busy time and sleep once the debt exceeds 5 ms.

        Returns the number of seconds actually slept.  Sleeps in small slices
        so a callable ``stop`` can abort early.
        """
        with self._lock:
            rate = self._rate
            if rate >= 0.999:
                return 0.0
            self._debt += busy
            if self._debt < 0.005:
                return 0.0
            target = self._debt * (1.0 / rate - 1.0)
            self._debt = 0.0

        return self._sleep(target, stop)

    def pace(self, elapsed: float, stop=None) -> float:
        """Generation-level pacing: sleep until the generation has taken
        ``max(elapsed, elapsed/rate)`` wall seconds.  Returns seconds slept.
        """
        with self._lock:
            rate = self._rate
            if rate >= 0.999:
                return 0.0
            target_wall = elapsed / rate
            target = max(elapsed, target_wall) - elapsed
            if target <= 0.0:
                return 0.0

        return self._sleep(target, stop)

    def _sleep(self, target: float, stop=None) -> float:
        target = min(target, 1.0)
        slept = 0.0
        slice_ = 0.025
        while slept < target:
            if callable(stop) and stop():
                break
            remaining = target - slept
            this_sleep = min(slice_, remaining)
            time.sleep(this_sleep)
            slept += this_sleep
        return slept

    def label(self) -> str:
        """Human-readable percentage label, e.g. ``"50%"``."""
        return f"{self.rate * 100:.0f}%"
