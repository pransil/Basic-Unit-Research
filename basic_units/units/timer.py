"""Learns when an effect follows its cue: an expected delay and how far off it usually is.

Its clock ticks once per event, not once per step. What it sees is the log of the last delay, and it
predicts the next one with the same parts that predict observations (levels.py): a running mean,
which is good after a few examples, and a linear model of the last delays, which finds a sequential
pattern. What neither explains is the spread. That gives a full distribution of "when", and from it
the chance that the effect comes on the very next step.
"""

from __future__ import annotations

import math

import numpy as np

from basic_units.eval import LinearAR
from basic_units.levels import GreedyControl, Levels, RecordControl, RunningAverage
from basic_units.units.gate import RunningMean

ORDER = 4  # delays the linear model looks back
MEMORY = 30  # events over which tools are compared and the spread is measured


class Timer:
    def __init__(self, structure: str, use: tuple[str, ...] = ("mean", "linear")):
        make = {
            "mean": lambda: RunningAverage(1, rate=0.01),
            "linear": lambda: LinearAR(1, ORDER, ridge=0.01),
        }
        tools = [make[name]() for name in use]
        kind = {"mix": "mixture"}.get(structure, structure)
        costs = [tool.cost for tool in tools]
        if kind == "greedy":
            control = GreedyControl(
                len(tools), 1, costs, check=2, margin=0.05, memory=MEMORY, lam=0.0
            )
        else:
            control = RecordControl(len(tools), 1, kind, [MEMORY], 0.1, 0.0, costs)
        self.levels = Levels(tools, 1, kind, control, names=list(use))
        self._mean: float | None = None  # of the next log delay
        self._error, self._scored = RunningMean(1, 1 / MEMORY), 0  # squared error, and events
        self._first = 0.0

    def learn(self, delay: int) -> None:
        """One event: the effect came `delay` steps after its cue."""
        log = math.log(delay)
        if self._mean is None:
            self._first = log  # everything is learned relative to the first delay ever seen
        else:
            self._error.update(np.array([(log - self._mean) ** 2]))
            self._scored += 1
        self._mean = self._first + float(self.levels.step(np.array([log - self._first]))[0])

    def expects(self) -> tuple[float, float] | None:
        """The expected delay in steps, and the spread of its log. None before the first event. With
        one event there is no spread to go by yet, so it starts wide, at 0.5."""
        if self._mean is None:
            return None
        guess = 2 / (self._scored + 2)  # the first guess counts as two events, then fades
        square = guess * 0.5**2 + (1 - guess) * float(self._error.value()[0])
        return math.exp(self._mean), math.sqrt(square)

    def _before(self, steps: float) -> float:
        """Chance that the delay is shorter than `steps`."""
        if steps <= 0:
            return 0.0
        mean, spread = self.expects()
        return 0.5 * math.erfc((math.log(mean) - math.log(steps)) / (spread * math.sqrt(2)))

    def hazard(self, waited: int) -> float:
        """Chance that the effect comes on the next step, after `waited` steps without it."""
        before, until = self._before(waited + 0.5), self._before(waited + 1.5)
        return 1.0 if before >= 1 else min((until - before) / (1 - before), 1.0)

    def surprise(self, delay: int) -> float:
        """Bits of surprise if the effect comes after exactly `delay` steps."""
        chance = self._before(delay + 0.5) - self._before(delay - 0.5)
        return -math.log2(max(chance, 1e-12))
