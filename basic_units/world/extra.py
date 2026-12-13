"""Extra channels, each with a rule that tells how complex a predictor it needs.

steady   holds 0 or 1 for long stretches               -> persistence
drift    a slow straight line up and down, plus noise  -> linear
chaos    x' = r x (1 - x): a straight line fails       -> nonlinear
regime   holds still, then follows the chaos rule, in turns of about the same length

All are off by default. They have random streams of their own, so switching one on leaves the rest
of the world as it was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PERSISTENCE, MEAN, LINEAR, NONLINEAR = 0, 1, 2, 3  # simplest predictor that is good enough
NAMES = ("steady", "drift", "chaos", "regime")
DRIFT_NOISE = 0.1
CHAOS = 3.99  # r of the regime channel


@dataclass(frozen=True)
class Channel:
    obs: np.ndarray
    oracle: np.ndarray  # row t predicts obs[t + 1]
    needed: np.ndarray  # for predicting step t + 1 from step t


def _steady(hold: float, steps: int, rng: np.random.Generator) -> Channel:
    flips = rng.random(steps) < 1 / hold
    x = (np.cumsum(flips) + rng.integers(2)) % 2.0
    return Channel(x, x + (1 - 2 * x) / hold, np.full(steps, PERSISTENCE))


def _drift(slope: float, steps: int, rng: np.random.Generator) -> Channel:
    """A triangle wave between -1 and 1."""
    phase = rng.uniform(0, 4) + slope * np.arange(steps + 1)
    line = np.abs(phase % 4 - 2) - 1
    return Channel(line[:-1] + rng.normal(0, DRIFT_NOISE, steps), line[1:], np.full(steps, LINEAR))


def _follow(chaotic: np.ndarray, r: float, rng: np.random.Generator) -> np.ndarray:
    """x' = r x (1 - x) after every step marked chaotic, x' = x after the others."""
    x = np.empty(len(chaotic))
    x[0] = rng.uniform(0.1, 0.9)
    for t in range(1, len(x)):
        x[t] = r * x[t - 1] * (1 - x[t - 1]) if chaotic[t - 1] else x[t - 1]
    return x


def _chaos(r: float, steps: int, rng: np.random.Generator) -> Channel:
    x = _follow(np.ones(steps, dtype=bool), r, rng)
    return Channel(x, r * x * (1 - x), np.full(steps, NONLINEAR))


def _regime(length: float, steps: int, rng: np.random.Generator) -> Channel:
    """The oracle knows which rule holds for the coming step, so a switch does not surprise it."""
    chaotic, now, at = np.zeros(steps, dtype=bool), False, 0
    while at < steps:
        until = at + int(rng.uniform(0.8, 1.2) * length)
        chaotic[at:until] = now
        now, at = not now, until
    x = _follow(chaotic, CHAOS, rng)
    oracle = np.where(chaotic, CHAOS * x * (1 - x), x)
    return Channel(x, oracle, np.where(chaotic, NONLINEAR, PERSISTENCE))


def extra_channels(cfg: dict, steps: int, rng: np.random.Generator) -> dict[str, Channel]:
    """Every channel that is on, in the order of NAMES."""
    make = {"steady": _steady, "drift": _drift, "chaos": _chaos, "regime": _regime}
    streams = dict(zip(NAMES, rng.spawn(len(NAMES)), strict=True))
    return {n: make[n](cfg[n], steps, streams[n]) for n in NAMES if cfg[n] is not None}
