"""Gates that weigh the fast unit against the slow one (SPEC §4.3)."""

from __future__ import annotations

import numpy as np


class RunningMean:
    """Exponential moving average that is unbiased from the first value on. Zero before that."""

    def __init__(self, n: int, rate: float):
        self._sum, self._weight, self._rate = np.zeros(n), 0.0, rate

    def update(self, value: np.ndarray) -> None:
        self._sum += self._rate * (value - self._sum)
        self._weight += self._rate * (1 - self._weight)

    def value(self) -> np.ndarray:
        return self._sum / self._weight if self._weight else self._sum


class ReliabilityGate:
    """g = the inverse-variance weight of slow+fast against slow alone, from running squared errors.

    `per_channel` judges every output channel by its own record. Otherwise one g, from the error
    averaged over all channels, is used for the whole prediction.
    """

    def __init__(self, n_obs: int, rate: float, per_channel: bool):
        self.per_channel = per_channel
        self._slow, self._fast = RunningMean(n_obs, rate), RunningMean(n_obs, rate)

    def update(self, slow_error: np.ndarray, fast_error: np.ndarray) -> None:
        """Errors of the slow prediction alone, and of slow + the whole fast read."""
        self._slow.update(np.square(slow_error))
        self._fast.update(np.square(fast_error))

    def value(self) -> np.ndarray:
        slow, fast = self._slow.value() + 1e-12, self._fast.value() + 1e-12
        if not self.per_channel:
            slow, fast = np.full_like(slow, slow.mean()), np.full_like(fast, fast.mean())
        return slow / (slow + fast)
