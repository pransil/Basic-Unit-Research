"""A fixed bank of decay filters, read out by recursive least squares.

Each input channel feeds K leaky traces with log-spaced time constants,

    x_k <- x_k + (u - x_k) / tau_k,

so the bank holds a blurred record of the past whose blur grows with the lag (the Laplace /
SITH idea). A plain leak peaks at lag 0 and only fades, so with `order` > 1 each leak feeds a
chain of further leaks with the same tau (a gamma filter): stage n peaks near lag (n - 1) tau, which
gives bumps at chosen lags that a linear readout can pick out. Nothing in the bank learns, so there is no backprop through time; only the linear
readout learns, by recursive least squares, one step at a time. Its predictive variance is the
readout's: residual noise times (1 + how new these features are, x' P x).
"""

from __future__ import annotations

import numpy as np

from basic_units.units.predict import VAR_FLOOR, Prediction


def log_taus(lo: float, hi: float, k: int) -> list[float]:
    return list(np.geomspace(lo, hi, k))


class DecayBank:
    def __init__(
        self,
        n_obs: int,
        taus: list[float] | None = None,
        targets: list[int] | None = None,
        inputs: list[int] | None = None,
        ridge: float = 1.0,
        forget: float = 1.0,
        noise_rate: float = 0.001,
        order: int = 1,
    ):
        """`inputs` are the channels that feed the bank and `targets` the channels predicted (all by
        default). `forget` below 1 lets the readout follow a rule that changes."""
        self.taus = np.array(taus if taus is not None else log_taus(1, 3000, 16), float)
        if (self.taus < 1).any():
            raise ValueError("decay bank: every tau must be at least one step")
        self.inputs = list(range(n_obs)) if inputs is None else list(inputs)
        self.targets = list(range(n_obs)) if targets is None else list(targets)
        self.forget, self._rate = forget, noise_rate
        self.order = order
        n = len(self.inputs) * len(self.taus) * order + 1
        self.traces = np.zeros((order, len(self.inputs) * len(self.taus)))
        self._p = np.eye(n) / ridge
        self.weights = np.zeros((n, len(self.targets)))
        self._x: np.ndarray | None = None
        self._noise = np.ones(len(self.targets))
        self._seen = 0
        self.cost = 3 * n * n + 2 * n * len(self.targets)

    def features(self) -> np.ndarray:
        return np.append(self.traces.ravel(), 1.0)

    def step(self, obs: np.ndarray) -> Prediction:
        obs = np.asarray(obs, float)
        target = obs[self.targets]
        if self._x is not None:
            x = self._x
            err = target - x @ self.weights
            rate = max(self._rate, 1 / (self._seen + 2))
            self._noise += rate * (err**2 - self._noise)
            self._seen += 1
            px = self._p @ x
            gain = px / (self.forget + x @ px)
            self.weights += np.outer(gain, err)
            self._p = (self._p - np.outer(gain, px)) / self.forget
        u = np.repeat(obs[self.inputs], len(self.taus))
        rates = np.tile(1 / self.taus, len(self.inputs))
        for stage in range(self.order):  # each stage leaks toward the one before, after its update
            self.traces[stage] += rates * (u - self.traces[stage])
            u = self.traces[stage]
        self._x = self.features()
        newness = float(self._x @ self._p @ self._x)
        mean = self._x @ self.weights
        return Prediction(mean, np.maximum(self._noise * (1 + newness), VAR_FLOOR))
