"""The cue-effect pairer: which channel's flash announces which other channel's flash, and when.

For every ordered pair of watched channels (cue, effect) it runs a hazard unit (hazard.py), which
learns the delay from that cue to that effect as if the pair were real. Each step, the pair earns
the bits it saves on the effect channel against the effect's own base rate:

    evidence[c, e] += bits(effect now | base rate) - bits(effect now | hazard of pair c -> e)

Both sides predict before they see the step, so this is a prequential log-likelihood ratio: a pair
that is not real gains nothing on average, however it fits its delays, and a real one gains about
the bits that knowing "when" is worth per event (1.3 bits per event at a 30% spread, from the delays
experiment). A pair is accepted once its evidence passes `threshold` bits; each effect then follows
its best cue.

Cost: one hazard unit per ordered pair, so channels^2 per step. Fine for a handful of lamps; a
larger world would need candidates proposed first (by co-occurrence) and only those tracked.
"""

from __future__ import annotations

import numpy as np

from basic_units.units.hazard import HazardUnit
from basic_units.units.predict import VAR_FLOOR, Prediction, bernoulli_bits


class Pairer:
    family = "bernoulli"  # its mean is the chance of a flash on the next step

    def __init__(
        self,
        n_obs: int,
        channels: list[int] | None = None,
        threshold: float = 10.0,
        **hazard: float,
    ):
        """`channels` are the observation channels watched (all by default); results are indexed
        by position in this list."""
        self.channels = list(range(n_obs)) if channels is None else list(channels)
        self.threshold = threshold
        n = len(self.channels)
        self.units = {
            (c, e): HazardUnit(cue=self.channels[c], effect=self.channels[e], **hazard)
            for c in range(n)
            for e in range(n)
            if c != e
        }
        self.evidence = np.zeros((n, n))
        np.fill_diagonal(self.evidence, np.nan)
        self._onsets, self._steps = np.zeros(n), 0
        self._prev = np.zeros(n)
        self._chance = {pair: None for pair in self.units}
        self._base: np.ndarray | None = None
        self.cost = 40 * n * (n - 1)

    def step(self, obs: np.ndarray) -> Prediction:
        x = np.asarray(obs, float)[self.channels]
        on = (x > 0.5) & (self._prev <= 0.5)
        self._prev = x
        if self._base is not None:
            for (c, e), h in self._chance.items():
                self.evidence[c, e] += bernoulli_bits(on[e], self._base[e]) - bernoulli_bits(
                    on[e], h
                )
        self._onsets += on
        self._steps += 1
        self._base = (self._onsets + 0.5) / (self._steps + 1)
        for pair, unit in self.units.items():
            self._chance[pair] = unit.observe(obs)
        return self.predict()

    def pairs(self) -> list[tuple[int, int]]:
        """(cue, effect) channel numbers of the accepted pairs, the best cue for each effect."""
        out = []
        for e in range(len(self.channels)):
            column = np.where(np.isnan(self.evidence[:, e]), -np.inf, self.evidence[:, e])
            c = int(np.argmax(column))
            if column[c] > self.threshold:
                out.append((self.channels[c], self.channels[e]))
        return out

    def predict(self) -> Prediction:
        """Chance of a flash on the next step for each watched channel: from its best accepted
        cue, or else its base rate."""
        p = self._base.copy()
        index = {ch: i for i, ch in enumerate(self.channels)}
        for cue, effect in self.pairs():
            p[index[effect]] = self._chance[(index[cue], index[effect])]
        return Prediction(p, np.maximum(p * (1 - p), VAR_FLOOR))
