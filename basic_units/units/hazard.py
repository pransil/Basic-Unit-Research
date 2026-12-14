"""The hazard unit: the chance, on each step, that an effect comes now, given how long ago its cue was.

It is told which channel is the cue and which the effect (the pairer finds that out). It learns,
one event at a time:

- the delay from cue to effect, as a Gaussian on the log delay with a normal-gamma posterior, so a
  handful of events gives a wide guess and many give a sharp one;
- how often a cue is never followed by its effect (a beta posterior);
- the base rate of effects that come with no cue waiting.

Per step it turns these into the chance of an effect on the next step, from every cue still
waiting. A cue whose effect is overdue beyond `patience` spreads of the log delay is counted as one
whose effect never came, and dropped. The prediction is a Bernoulli: mean p, variance p (1 - p).
"""

from __future__ import annotations

import math

import numpy as np

from basic_units.units.predict import VAR_FLOOR, Prediction


def _below(log_x: float, mu: float, sd: float) -> float:
    return 0.5 * math.erfc((mu - log_x) / (sd * math.sqrt(2)))


class HazardUnit:
    def __init__(
        self,
        cue: int,
        effect: int,
        kappa0: float = 0.01,
        alpha0: float = 1.0,
        spread0: float = 0.5,
        patience: float = 4.0,
    ):
        """`spread0` is the first guess of the spread of the log delay, worth `alpha0` events."""
        self.cue, self.effect, self.patience = cue, effect, patience
        self._k0, self._a0, self._b0 = kappa0, alpha0, alpha0 * spread0**2
        self._n, self._sum, self._sq = 0, 0.0, 0.0  # log delays seen
        self._came, self._missed = 0, 0
        self._steps, self._lone = 0, 0  # steps, and effects with no cue waiting
        self._prev_cue, self._prev_effect = 0.0, 0.0
        self._cached: tuple[int, tuple[float, float]] | None = None
        self.pending: list[int] = []  # steps at which cues that still wait came
        self._t = -1
        self.cost = 40

    @property
    def delays_seen(self) -> int:
        return self._n

    def _posterior(self) -> tuple[float, float]:
        """Mean and spread of the next log delay (the predictive, as a Gaussian)."""
        if self._cached is None or self._cached[0] != self._n:
            self._cached = (self._n, self._fit())
        return self._cached[1]

    def _fit(self) -> tuple[float, float]:
        n = self._n
        mean = self._sum / n
        k1, a1 = self._k0 + n, self._a0 + n / 2
        ss = self._sq - n * mean**2
        b1 = self._b0 + 0.5 * ss + self._k0 * n * mean**2 / (2 * k1)
        # the prior mean is the first delay's log, so mu0 = mean is used here (kappa0 is tiny)
        scale2 = b1 * (k1 + 1) / (a1 * k1)
        nu = 2 * a1
        var = scale2 * nu / (nu - 2) if nu > 2 else 3 * scale2
        return mean, math.sqrt(var)

    def expects(self) -> tuple[float, float] | None:
        """The typical delay in steps, and the spread of its log. None before the first delay."""
        if self._n == 0:
            return None
        mu, sd = self._posterior()
        return math.exp(mu), sd

    def omission(self) -> float:
        return (self._missed + 1) / (self._came + self._missed + 2)

    def _base(self) -> float:
        return (self._lone + 0.5) / (self._steps + 1)

    def _hazard(self, waited: int, mu: float, sd: float, omit: float) -> float:
        """Chance the effect comes on the next step, `waited` steps after its cue, given not yet."""
        before = _below(math.log(waited + 0.5), mu, sd) if waited > 0 else 0.0
        until = _below(math.log(waited + 1.5), mu, sd)
        alive = (1 - omit) * (1 - before)
        return (1 - omit) * (until - before) / max(alive + omit, 1e-12)

    def step(self, obs: np.ndarray) -> Prediction:
        p = self.observe(obs)
        return Prediction(np.array([p]), np.array([max(p * (1 - p), VAR_FLOOR)]))

    def observe(self, obs) -> float:
        """Learn from one step; return the chance of an effect on the next (`step` without arrays)."""
        self._t += 1
        cue, effect = float(obs[self.cue]), float(obs[self.effect])
        cue_on, effect_on = cue > 0.5 >= self._prev_cue, effect > 0.5 >= self._prev_effect
        self._prev_cue, self._prev_effect = cue, effect
        self._steps += 1
        if effect_on:
            if self.pending:
                self._learn(self._t - self._match())
            else:
                self._lone += 1
        self._expire()
        if cue_on:
            self.pending.append(self._t)
        return self.chance()

    def _match(self) -> int:
        """The waiting cue that best explains an effect now, removed from the list. With few delays
        known, the latest cue: taking an older one whose effect never came would teach a delay that
        is too long, and the mistake feeds on itself."""
        if self._n < 3 or len(self.pending) == 1:
            return self.pending.pop()
        mu, sd = self._posterior()
        score = [-((math.log(max(self._t - c, 1)) - mu) ** 2) for c in self.pending]
        best = len(score) - 1 - int(np.argmax(score[::-1]))  # the latest, on a tie
        return self.pending.pop(best)

    def _learn(self, delay: int) -> None:
        log = math.log(max(delay, 1))
        self._n += 1
        self._sum += log
        self._sq += log * log
        self._came += 1

    def _expire(self) -> None:
        if self._n == 0 or not self.pending:
            return
        mu, sd = self._posterior()
        limit = math.exp(mu + self.patience * sd)
        kept = [c for c in self.pending if self._t - c <= limit]
        self._missed += len(self.pending) - len(kept)
        self.pending = kept

    def chance(self) -> float:
        """Chance of an effect on the next step."""
        quiet = 1 - self._base()
        if self._n and self.pending:
            mu, sd = self._posterior()
            omit = self.omission()
            for c in self.pending:
                quiet *= 1 - self._hazard(self._t - c, mu, sd, omit)
        return min(max(1 - quiet, 0.0), 1.0)
