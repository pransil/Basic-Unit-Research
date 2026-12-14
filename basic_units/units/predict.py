"""What every new unit returns: a mean and a variance per channel, for the next step.

This is a light form of the "mean and variance" tool contract (docs/decisions/
2026-12-13-unit-catalog-direction.md, question 1). Units call `step(obs)` with the observation at
t, learn from it (it is the target of their last prediction), and return their prediction for t + 1.
Scores are kept in bits next to squared error, so a unit that is right and sure gains more than
one that is right by luck.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

VAR_FLOOR = 1e-4  # no channel is ever predicted surer than this


class Prediction(NamedTuple):
    mean: np.ndarray
    var: np.ndarray


def gaussian_bits(target: np.ndarray, p: Prediction) -> float:
    """Code length of `target` under independent Gaussians, summed over channels, in bits."""
    var = np.maximum(p.var, VAR_FLOOR)
    nats = 0.5 * np.log(2 * np.pi * var) + (target - p.mean) ** 2 / (2 * var)
    return float(nats.sum() / math.log(2))


def bernoulli_bits(happened: bool, chance: float) -> float:
    """Code length of a yes/no event that was given `chance`, in bits."""
    chance = min(max(chance, 1e-9), 1 - 1e-9)
    return -math.log2(chance if happened else 1 - chance)


class Welford:
    """Running mean and sum of squared deviations of a vector, with a count."""

    def __init__(self, n: int):
        self.n, self.mean, self.m2 = 0, np.zeros(n), np.zeros(n)

    def add(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def var(self) -> np.ndarray:
        return self.m2 / max(self.n - 1, 1)
