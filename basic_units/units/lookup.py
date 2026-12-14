"""A lookup table on symbols: the last `history` symbols name a context, and the table keeps the
running mean, spread and count of what followed that context.

Its variance has two parts: the spread seen in the context (noise), and how few times the context
has been seen (unknown). Before a context has any count, it predicts the mean of everything, with
the spread of everything. The hard-key twin of the fast unit.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from basic_units.units.predict import VAR_FLOOR, Prediction, Welford


class LookupTable:
    def __init__(
        self,
        n_obs: int,
        symbolize: Callable[[np.ndarray], tuple[int, ...]],
        history: int = 2,
        prior: float = 1.0,
    ):
        """`prior` is how many examples the overall spread counts for in a context's spread."""
        self.symbolize, self.prior = symbolize, prior
        self._past: deque[tuple[int, ...]] = deque(maxlen=history)
        self._table: dict[tuple, Welford] = {}
        self._all = Welford(n_obs)
        self._key: tuple | None = None
        self.last_count = 0
        self.cost = 4 * n_obs  # multiply-adds per step; one dictionary lookup

    def __len__(self) -> int:
        return len(self._table)

    def step(self, obs: np.ndarray) -> Prediction:
        obs = np.asarray(obs, float)
        if self._key is not None:
            self._table.setdefault(self._key, Welford(len(obs))).add(obs)
        self._all.add(obs)
        self._past.append(self.symbolize(obs))
        self._key = tuple(self._past) if len(self._past) == self._past.maxlen else None
        return self.predict()

    def predict(self) -> Prediction:
        spread = self._all.var() if self._all.n > 1 else np.ones_like(self._all.mean)
        cell = self._table.get(self._key) if self._key is not None else None
        self.last_count = 0 if cell is None else cell.n
        if cell is None:
            return Prediction(self._all.mean.copy(), np.maximum(spread * 2, VAR_FLOOR))
        n = cell.n
        noise = (cell.m2 + self.prior * spread) / (n - 1 + self.prior)
        return Prediction(cell.mean.copy(), np.maximum(noise * (1 + 1 / n), VAR_FLOOR))
