"""The fast unit: a bank of memories, each written in one shot, that fade (SPEC §4.2).

A memory is a key (the context), a value (what to add to the slow prediction in that context) and a
strength. Reading blends the values by strength and by how similar each key is to the query.
"""

from __future__ import annotations

import numpy as np


class FastUnit:
    def __init__(
        self, n_key: int, n_obs: int, capacity: int, temp: float, gamma: float, s_min: float
    ):
        """`temp` is in squared-distance units: a key that is `temp` further away counts 1/e as much."""
        self.keys = np.zeros((capacity, n_key))
        self.values = np.zeros((capacity, n_obs))
        self.strength = np.zeros(capacity)
        self.temp, self.gamma, self.s_min = temp, gamma, s_min
        self._n = 0  # memories 0 .. n-1 are live
        self.weights = np.zeros(0)  # of the live memories in the last read

    def __len__(self) -> int:
        return self._n

    def read(self, query: np.ndarray) -> np.ndarray:
        """Sum of values, weighted by strength x softmax(-squared distance / temp)."""
        n = self._n
        if n == 0:
            self.weights = np.zeros(0)
            return np.zeros(self.values.shape[1])
        closeness = -((self.keys[:n] - query) ** 2).sum(1) / self.temp
        similar = np.exp(closeness - closeness.max())
        self.weights = self.strength[:n] * similar / similar.sum()
        return self.weights @ self.values[:n]

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        """Store at full strength. A full bank gives up its weakest memory."""
        if self._n < len(self.strength):
            slot = self._n
            self._n += 1
        else:
            slot = int(self.strength.argmin())
        self.keys[slot], self.values[slot], self.strength[slot] = key, value, 1.0

    def fade(self) -> None:
        """One step of decay: s <- gamma * s. Memories below s_min are deleted."""
        self.strength[: self._n] *= self.gamma
        self._drop_faded()

    def _drop_faded(self) -> None:
        keep = self.strength[: self._n] >= self.s_min
        if not keep.all():
            n = int(keep.sum())
            for a in (self.keys, self.values, self.strength):
                a[:n] = a[: self._n][keep]
            self._n = n
