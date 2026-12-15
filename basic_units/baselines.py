"""External baselines: textbook online predictors, to measure the router against
(experiments/2026-12-14-baselines.md).

FixedShareControl   expert advice with a share (Herbster and Warmuth 1998), as the control of a
                    mixture over the router's own tools: what the router's own machinery buys
LinearAR(forget=)   recursive least squares with a forgetting factor lives in eval.py
Kalman              a local level (and trend) per channel: the classic mean-and-variance predictor
OnlineRNN           a GRU or LSTM trained online by truncated backprop through time: the standard
                    backprop unit that SPEC §1 asks us to beat
best_switching      the least error any sequence of the router's tools with at most k switches
                    could have had: a bound, known only in hindsight

Every predictor is run like every model: `step(obs)` takes in step t and returns its prediction of
step t + 1, having learned from step t only after predicting it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from basic_units.levels import Levels
from basic_units.units.predict import VAR_FLOOR, Prediction

# ---------------------------------------------------------------- Fixed Share


class FixedShareControl:
    """Exponential weights on each tool's squared error, in units of the usual error of the channel,
    and after every step a share `alpha` of the weight spread evenly over the tools. Per channel.

        w <- w * exp(-eta * error**2 / usual);   w <- (1 - alpha) * w / sum(w) + alpha / n_tools

    With alpha = 0 it is Hedge, which cannot switch back once a tool has been wrong for long. Nothing
    is trained and nothing knows the context: no signals, no learned gate, no hidden states.
    """

    def __init__(self, n_tools: int, n_obs: int, eta: float, alpha: float):
        if not 0 <= alpha < 1:
            raise ValueError(f"alpha must be in [0, 1), not {alpha}")
        self.shape, self.eta, self.alpha = (n_tools, n_obs), eta, alpha
        self.on = np.ones(n_tools, dtype=bool)
        self.cover = np.ones(
            self.shape, dtype=bool
        )  # Levels sets it when tools cover some channels
        self._w: np.ndarray | None = None

    def _mask(self) -> np.ndarray:
        return self.cover & self.on[:, None]

    def _even(self) -> np.ndarray:
        mask = self._mask()
        return mask / np.maximum(mask.sum(0), 1)

    def value(self, features=None) -> np.ndarray:
        return (self._even() if self._w is None else self._w).copy()

    def observe(self, parts, target, without, with_, scale) -> None:
        mask = self._mask()
        w = self._even() if self._w is None else self._w
        loss = np.where(mask, np.asarray(with_) ** 2 / np.asarray(scale), 0.0)
        logw = np.where(mask, np.log(np.maximum(w, 1e-300)) - self.eta * loss, -np.inf)
        logw -= logw.max(0)
        w = np.where(mask, np.exp(logw), 0.0)
        w /= np.maximum(w.sum(0), 1e-300)
        self._w = (1 - self.alpha) * w + self.alpha * self._even()


def build_fixed_share(cfg: dict, n_obs: int, eta: float, alpha: float) -> Levels:
    """A mixture over the tools of `levels.use`, made as the router makes them, under Fixed Share."""
    from basic_units.models import _make_levels  # models imports much; only needed here

    use = cfg["levels"]["use"]
    control = FixedShareControl(len(use), n_obs, eta, alpha)
    tools = _make_levels(use, cfg, n_obs)
    return Levels(tools, n_obs, "mixture", control, names=use, sees_state=False)


# ---------------------------------------------------------------- Kalman


class Kalman:
    """A local level per channel, plus a local trend if `q_trend` > 0, under noise of unknown size.

        level' = level + trend + N(0, q_level * r);   trend' = trend + N(0, q_trend * r)
        obs    = level + N(0, r)

    The prediction depends only on the ratios q / r. The noise r is estimated on the way, from the
    innovations, and sets the variance it returns. With `tool`, `step` returns the mean only.
    """

    RATE = 0.01  # of the running estimate of r

    def __init__(self, n_obs: int, q_level: float, q_trend: float, tool: bool = False):
        self.trend = q_trend > 0
        self._q = np.array([q_level, q_trend])
        self._f = np.array([[1.0, 1.0 if self.trend else 0.0], [0.0, 1.0]])
        self._m = np.zeros((n_obs, 2))  # predicted state for the coming step
        self._p = np.zeros((n_obs, 2, 2))
        self._r = np.ones(n_obs)
        self._started, self.tool = False, tool
        self.cost = 30 * n_obs

    def step(self, obs: np.ndarray, target: np.ndarray | None = None):
        obs = np.asarray(obs, float)
        if not self._started:
            self._m[:, 0] = obs
            self._p[:] = np.diag([0.0, 1.0 if self.trend else 0.0])
            self._started = True
        else:
            s = self._p[:, 0, 0] + 1.0
            v = obs - self._m[:, 0]
            self._r += self.RATE * (v**2 / s - self._r)
            gain = self._p[:, :, 0] / s[:, None]
            self._m += gain * v[:, None]
            self._p -= gain[:, :, None] * self._p[:, None, 0, :]
        f = self._f
        self._m = self._m @ f.T
        self._p = f @ self._p @ f.T + np.diag(self._q)
        mean = self._m[:, 0].copy()
        if self.tool:
            return mean
        var = np.maximum((self._p[:, 0, 0] + 1.0) * self._r, VAR_FLOOR)
        return Prediction(mean, var)


# ---------------------------------------------------------------- online GRU and LSTM


class OnlineRNN:
    """A GRU or LSTM with a linear readout, predicting the next observation from all channels.

    On every step it first learns from the observation that has just arrived: it runs over the last
    `window` inputs from the state it held before them, and takes one Adam step on their squared
    errors (truncated backprop through time). Then it predicts the next step from the same window.
    """

    def __init__(self, n_obs: int, kind: str, hidden: int, window: int, lr: float, seed: int):
        if kind not in ("gru", "lstm"):
            raise ValueError(f"unknown kind {kind!r}")
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            make = nn.GRU if kind == "gru" else nn.LSTM
            self.rnn, self.head = make(n_obs, hidden), nn.Linear(hidden, n_obs)
        self.kind, self.window = kind, window
        params = [*self.rnn.parameters(), *self.head.parameters()]
        self.params = sum(p.numel() for p in params)
        self._optimiser = torch.optim.Adam(params, lr=lr)
        zero = torch.zeros(1, 1, hidden)
        self._start = zero if kind == "gru" else (zero, zero.clone())
        self._inputs: list[torch.Tensor] = []
        self.cost = 6 * window * self.params  # multiply-adds per step, about

    def _run(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        out, _ = self.rnn(torch.stack(inputs)[:, None, :], self._start)
        return self.head(out[:, 0])

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        if self._inputs:  # learn from the step that has just arrived
            targets = torch.stack([*self._inputs[1:], x])
            loss = ((self._run(self._inputs) - targets) ** 2).mean()
            self._optimiser.zero_grad()
            loss.backward()
            self._optimiser.step()
        self._inputs.append(x)
        if len(self._inputs) > self.window:  # move the start of the window on by one step
            with torch.no_grad():
                _, self._start = self.rnn(self._inputs.pop(0)[None, None, :], self._start)
        with torch.no_grad():
            return self._run(self._inputs)[-1].numpy().astype(np.float64)


# ---------------------------------------------------------------- the best the router could do


def best_switching(
    cost: np.ndarray, switches: int | None, covers: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """The least total cost of any sequence of tools with at most `switches` changes of tool.

    cost      steps by tools, e.g. each tool's squared error on one channel
    switches  None = no limit: the best tool on every step
    covers    tools that may be used (default all)
    Returns the total and the tool used on each step.
    """
    cost = np.asarray(cost, float)
    if covers is not None:
        cost = np.where(np.asarray(covers, bool)[None], cost, np.inf)
    if switches is None:
        path = cost.argmin(1)
        return float(cost[np.arange(len(cost)), path].sum()), path
    n, k = len(cost), switches
    v = np.full((k + 1, cost.shape[1]), np.inf)
    v[0] = cost[0]
    stayed = np.zeros((n, k + 1, cost.shape[1]), dtype=bool)
    came = np.zeros((n, k + 1), dtype=np.int64)  # the tool switched from, per step and count
    for t in range(1, n):
        best = np.full(k + 1, np.inf)
        if k:
            came[t, 1:] = v[:-1].argmin(1)
            best[1:] = v[:-1].min(1)
        stayed[t] = v <= best[:, None]
        v = cost[t] + np.minimum(v, best[:, None])
    j, tool = np.unravel_index(np.argmin(v), v.shape)
    total, path = float(v[j, tool]), np.zeros(n, dtype=np.int64)
    for t in range(n - 1, -1, -1):
        path[t] = tool
        if t and not stayed[t, j, tool]:
            tool, j = came[t, j], j - 1
    return total, path
