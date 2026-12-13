"""Delays between a cue and its effect: a mean, a repeating pattern and chance.

log(delay) = log(mean) + pattern part + random part. Working in logs makes the spread a share of the
delay, so a delay of 3,000 steps varies by hundreds where one of 30 varies by a few. `pattern` is
the share of the variance that follows a repeating sequence; the rest is chance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CYCLE = np.array([-1.0, -1.0, 1.0, 1.0])  # mean 0, variance 1: how the pattern repeats


@dataclass(frozen=True)
class Delays:
    steps: np.ndarray  # whole steps, at least 1
    expected: np.ndarray  # log delay expected by someone who knows the mean and the pattern


def draw(mean: float, spread: float, pattern: float, n: int, rng: np.random.Generator) -> Delays:
    """`spread` is the standard deviation of the log delay, `pattern` between 0 and 1."""
    cycle = np.roll(CYCLE, rng.integers(len(CYCLE)))[np.arange(n) % len(CYCLE)]
    expected = np.log(mean) + spread * np.sqrt(pattern) * cycle
    logs = expected + spread * np.sqrt(1 - pattern) * rng.normal(size=n)
    return Delays(np.maximum(np.rint(np.exp(logs)), 1).astype(int), expected)
