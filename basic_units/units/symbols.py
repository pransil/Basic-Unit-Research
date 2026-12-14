"""Turns an observation into a few symbols, without reading ground truth.

cell   the retina channel that is brightest: where the ball is
lamps  each lamp's level, rounded to one of `bins` steps between the lowest and highest value that
       channel has shown so far
"""

from __future__ import annotations

import numpy as np


class Symbolizer:
    def __init__(self, retina: slice | None, lamps: slice | None, bins: int = 5):
        self.retina, self.lamps, self.bins = retina, lamps, bins
        self._lo: np.ndarray | None = None
        self._hi: np.ndarray | None = None

    def __call__(self, obs: np.ndarray) -> tuple[int, ...]:
        out: list[int] = []
        if self.retina is not None:
            out.append(int(np.argmax(obs[self.retina])))
        if self.lamps is not None:
            x = obs[self.lamps].astype(float)
            if self._lo is None:
                self._lo, self._hi = x.copy(), x.copy()
            self._lo, self._hi = np.minimum(self._lo, x), np.maximum(self._hi, x)
            span = self._hi - self._lo
            level = np.where(span > 0, (x - self._lo) / np.where(span > 0, span, 1), 0.0)
            out.extend(int(b) for b in np.rint(level * (self.bins - 1)))
        return tuple(out)
