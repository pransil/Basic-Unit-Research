"""Extra channels, each with a rule that tells how complex a predictor it needs.

steady   holds 0 or 1 for long stretches               -> persistence
drift    a slow straight line up and down, plus noise  -> linear
echo     repeats a noise channel one step later, upside down while the context lamp is off.
         On average the two cancel, so a linear model sees nothing                  -> context
regime   holds still, then follows the rule of echo, in turns of about the same length

All are off by default. They have random streams of their own, so switching one on leaves the rest
of the world as it was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PERSISTENCE, MEAN, LINEAR, CONTEXT = 0, 1, 2, 3  # simplest predictor that is good enough
NAMES = ("steady", "drift", "echo", "regime")
DRIFT_NOISE = 0.1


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


def _turned(signal: np.ndarray, context: np.ndarray) -> np.ndarray:
    """`signal` while the context lamp is on, and upside down while it is off."""
    return signal * (2 * context - 1)


def _echo(signal: np.ndarray, context: np.ndarray) -> Channel:
    following = _turned(signal, context)  # what comes next is known now
    x = np.concatenate([[0.0], following[:-1]])
    return Channel(x, following, np.full(len(x), CONTEXT))


def _regime(
    length: float, signal: np.ndarray, context: np.ndarray, rng: np.random.Generator
) -> Channel:
    """The oracle knows which rule holds for the coming step, so a switch does not surprise it."""
    steps = len(signal)
    busy, now, at = np.zeros(steps, dtype=bool), False, 0
    while at < steps:
        until = at + int(rng.uniform(0.8, 1.2) * length)
        busy[at:until] = now
        now, at = not now, until
    turned, x = _turned(signal, context), np.zeros(steps)
    for t in range(1, steps):
        x[t] = turned[t - 1] if busy[t - 1] else x[t - 1]
    return Channel(x, np.where(busy, turned, x), np.where(busy, CONTEXT, PERSISTENCE))


def extra_channels(
    cfg: dict, context: np.ndarray, noise: np.ndarray, rng: np.random.Generator
) -> dict[str, Channel]:
    """Every channel that is on, in the order of NAMES. `context` is the context lamp and `noise`
    the noise channels: echo repeats the first of them, regime the second."""
    if (cfg["echo"] or cfg["regime"]) and noise.shape[1] < 2:
        raise ValueError("extra: echo and regime need at least 2 noise channels to repeat")
    steps, streams = len(context), dict(zip(NAMES, rng.spawn(len(NAMES)), strict=True))
    make = {
        "steady": lambda hold: _steady(hold, steps, streams["steady"]),
        "drift": lambda slope: _drift(slope, steps, streams["drift"]),
        "echo": lambda _: _echo(noise[:, 0], context),
        "regime": lambda length: _regime(length, noise[:, 1], context, streams["regime"]),
    }
    return {name: make[name](cfg[name]) for name in NAMES if cfg[name]}
