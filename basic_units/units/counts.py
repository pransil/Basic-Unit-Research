"""A counting model of sequences of symbols, for motifs.

For every context of the last d symbols (d = 0..depth) it counts which symbol came next. The chance
of the next symbol is smoothed from the deepest context down to no context at all:

    P_d(s) = (n_d(ctx, s) + a * P_{d-1}(s)) / (N_d(ctx) + a),

with P_{-1} uniform over the symbols seen so far plus one share for a symbol never seen (a
Dirichlet back-off, as in PPM or a hierarchical Dirichlet model). An unseen context passes the
shorter one's chances through unchanged, so a motif is predicted from its second occurrence, and a
context never seen is no worse than a shorter one.

Each symbol keeps the running mean and spread of the observations that showed it, so the chances
over symbols become a mean and a variance per channel. The variance is high where the next symbol is
uncertain (unknown or random onsets) and low inside a known motif.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable

import numpy as np

from basic_units.units.predict import VAR_FLOOR, Prediction, Welford

NEW = None  # stands for a symbol never seen


class CountModel:
    def __init__(
        self,
        n_obs: int,
        symbolize: Callable[[np.ndarray], tuple[int, ...]],
        depth: int = 4,
        concentration: float = 0.2,
    ):
        self.symbolize, self.depth, self.a = symbolize, depth, concentration
        self._counts: list[dict[tuple, dict]] = [
            defaultdict(lambda: defaultdict(float)) for _ in range(depth + 1)
        ]
        self._past: deque = deque(maxlen=depth)
        self._looks: dict[tuple, Welford] = {}  # symbol -> observations that showed it
        self._all = Welford(n_obs)
        self._n_obs = n_obs

    @property
    def cost(self) -> int:
        """Per step: every depth smooths over every symbol seen, and each symbol's look is mixed in."""
        symbols = len(self._looks) + 1
        return 10 * (self.depth + 1) * symbols + 4 * self._n_obs * symbols

    def _contexts(self) -> list[tuple]:
        past = tuple(self._past)
        return [past[len(past) - d :] if d else () for d in range(min(len(past), self.depth) + 1)]

    def chances(self) -> dict:
        """Chance of each symbol seen so far, and of a NEW one, on the next step."""
        seen = list(self._looks)
        p = {s: 1 / (len(seen) + 1) for s in seen} | {NEW: 1 / (len(seen) + 1)}
        for d, ctx in enumerate(self._contexts()):
            counts = self._counts[d].get(ctx)
            if not counts:
                continue
            total = sum(counts.values())
            p = {s: (counts.get(s, 0.0) + self.a * q) / (total + self.a) for s, q in p.items()}
        return p

    def step(self, obs: np.ndarray) -> Prediction:
        obs = np.asarray(obs, float)
        symbol = self.symbolize(obs)
        for d, ctx in enumerate(self._contexts()):
            self._counts[d][ctx][symbol] += 1
        self._looks.setdefault(symbol, Welford(len(obs))).add(obs)
        self._all.add(obs)
        self._past.append(symbol)
        return self.predict()

    def predict(self) -> Prediction:
        spread = self._all.var() if self._all.n > 1 else np.ones_like(self._all.mean)
        mean, second = np.zeros_like(self._all.mean), np.zeros_like(self._all.mean)
        for s, p in self.chances().items():
            if s is NEW:
                m, v = self._all.mean, 2 * spread
            else:
                look = self._looks[s]
                m, v = look.mean, look.var() if look.n > 1 else np.zeros_like(look.mean)
            mean += p * m
            second += p * (v + m**2)
        return Prediction(mean, np.maximum(second - mean**2, VAR_FLOOR))
