"""The fast unit: a bank of memories, each written in one shot, that fade (SPEC §4.2).

Two kinds of decay. "fixed" is the control: every memory fades at the same rate. "credit" lets a
memory keep its strength while it keeps lowering the prediction error.

A memory is a key (the context), a value (what to add to the slow prediction in that context) and a
strength. Reading blends the values by strength and by how similar each key is to the query.
"""

from __future__ import annotations

import numpy as np


class FastUnit:
    def __init__(
        self,
        n_key: int,
        n_obs: int,
        capacity: int,
        temp: float,
        s_min: float,
        decay: str,
        gamma: float,
        beta: float,
        lam: float,
        min_share: float,
        silence: float | None = None,
    ):
        """`temp` is in squared-distance units: a key that is `temp` further away counts 1/e as much.
        `min_share` is the softmax share from which a memory counts as having taken part in a read.
        `silence` adds a standing answer of zero to every read, as if from a memory at that squared
        distance: when nothing stored is closer than that, the bank says little. None is the SPEC's
        plain softmax, which always answers in full."""
        if decay not in ("fixed", "credit"):
            raise ValueError(f"unknown decay {decay!r}")
        self.keys = np.zeros((capacity, n_key))
        self.values = np.zeros((capacity, n_obs))
        self.strength, self.credit = np.zeros(capacity), np.zeros(capacity)
        self._born = np.zeros(capacity, dtype=int)
        self.temp, self.s_min, self.decay, self.gamma = temp, s_min, decay, gamma
        self.beta, self.lam, self.min_share, self.silence = beta, lam, min_share, silence
        self._n = 0  # memories 0 .. n-1 are live
        self._now, self._lost = 0, []
        self.share = np.zeros(0)  # softmax share of each live memory in the last read

    def __len__(self) -> int:
        return self._n

    def read(self, query: np.ndarray) -> np.ndarray:
        """Sum of values, weighted by strength x softmax(-squared distance / temp)."""
        n = self._n
        if n == 0:
            self.share = np.zeros(0)
            return np.zeros(self.values.shape[1])
        closeness = -((self.keys[:n] - query) ** 2).sum(1) / self.temp
        quiet = -np.inf if self.silence is None else -self.silence / self.temp
        top = max(closeness.max(), quiet)
        similar = np.exp(closeness - top)
        self.share = similar / (similar.sum() + np.exp(quiet - top))
        return (self.strength[:n] * self.share) @ self.values[:n]

    def stay_silent(self) -> np.ndarray:
        """A read that is zero because there is nothing to look up. No memory takes part in it."""
        self.share = np.zeros(self._n)
        return np.zeros(self.values.shape[1])

    def contributions(self) -> np.ndarray:
        """What each memory added to the last read."""
        return (self.strength[: self._n] * self.share)[:, None] * self.values[: self._n]

    def leave_one_out(self) -> np.ndarray:
        """What the last read would have been without each memory in turn. Exact, and as cheap as a
        read: taking one out only rescales the softmax shares of the others."""
        parts = self.contributions()
        rest = 1 - self.share[:, None]
        others = parts.sum(0) - parts
        return np.divide(others, rest, out=np.zeros_like(others), where=rest > 1e-9)

    def assign_credit(self, gain: np.ndarray) -> None:
        """`gain` is the error without each memory minus the error with it, for the last read."""
        used = np.flatnonzero(self.share >= self.min_share)
        self.credit[used] = self.beta * self.credit[used] + (1 - self.beta) * gain[used]

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        """Store at full strength. A full bank gives up its weakest memory."""
        if self._n < len(self.strength):
            slot = self._n
            self._n += 1
        else:
            slot = int(self.strength.argmin())
            self._lost.append((int(self._born[slot]), self._now))
        self.keys[slot], self.values[slot], self.strength[slot] = key, value, 1.0
        self.credit[slot], self._born[slot] = 0.0, self._now

    def fade(self) -> None:
        """One step of decay, then memories below s_min are deleted.

        fixed:   s <- gamma * s
        credit:  s <- s * exp(-lam * softplus(-credit))
        """
        n = self._n
        if self.decay == "fixed":
            self.strength[:n] *= self.gamma
        else:
            self.strength[:n] *= np.exp(-self.lam * np.logaddexp(0, -self.credit[:n]))
        self._now += 1
        self._drop_faded()

    def lives(self) -> list[tuple[int, int | None]]:
        """(step written, step lost) for every memory so far; None for the ones still there."""
        return sorted(self._lost) + [(int(b), None) for b in sorted(self._born[: self._n])]

    def _drop_faded(self) -> None:
        keep = self.strength[: self._n] >= self.s_min
        if not keep.all():
            n = int(keep.sum())
            self._lost += [(int(b), self._now) for b in self._born[: self._n][~keep]]
            for a in (self.keys, self.values, self.strength, self.credit, self._born):
                a[:n] = a[: self._n][keep]
            self._n = n
