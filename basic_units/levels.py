"""Predictors of rising complexity, put together in one of two ways.

mixture   every level predicts the next observation, and a weighted average is taken.
          Weights sum to 1 per channel. Every level learns the observation itself.
stack     every level predicts what the levels below it got wrong, and the corrections are added,
          each times a gate between 0 and 1. Phase 1's "slow + gate x fast" is a stack of two.

Both get the same levels, the same inputs and the same two kinds of control:

RecordControl    weights follow from each level's track record: its running squared error, kept over
                 several time scales at once. Nothing is trained.
LearnedControl   a small network sets the weights from the current context.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from basic_units.units.gate import RunningMean

FLOOR = 1e-5  # squared errors below this count as equally good


class RunningAverage:
    """Predicts each channel's running mean: the best there is for a channel of pure noise."""

    def __init__(self, n_obs: int, rate: float):
        self._mean, self.cost = RunningMean(n_obs, rate), 2 * n_obs

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        self._mean.update(obs if target is None else target)
        return self._mean.value().copy()


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(0))
    return e / e.sum(0)


class RecordControl:
    """Scores every level on every channel: the mean over time scales of its log running error, plus
    a price for its compute. Lower is better.

    mixture   softmax over the levels of -score / temp
    stack     each gate weighs the prediction with the level against the one without it, by the same
              rule. With one time scale and temp 1 that is the reliability gate of phase 1.
    """

    def __init__(
        self,
        n_levels: int,
        n_obs: int,
        structure: str,
        taus: list[float],
        temp: float,
        lam: float,
        costs: list[float],
    ):
        """`taus` are time scales in steps, `lam` the price in log error of the costliest level."""
        self.structure, self.temp = structure, temp
        top = max(costs) or 1.0
        self._price = lam * np.array(costs)[:, None] / top
        self._with, self._without = (
            [RunningMean((n_levels, n_obs), 1 / tau) for tau in taus] for _ in range(2)
        )
        self.on = np.ones(n_levels, dtype=bool)

    def update(self, without: np.ndarray | None, with_: np.ndarray, scale=None) -> None:
        """Errors, level by channel: with each level, and (stack only) without it."""
        for trace in self._with:
            trace.update(with_**2)
        if self.structure == "stack":
            for trace in self._without:
                trace.update(without**2)

    def observe(self, parts, target, without, with_, scale) -> None:
        self.update(without, with_, scale)

    def value(self, features: np.ndarray | None) -> np.ndarray:
        """Weight per level and channel. The same whatever the context, so `features` is ignored."""
        score = self._score(self._with) + self._price
        if self.structure == "mixture":
            return _softmax(np.where(self.on[:, None], -score / self.temp, -np.inf))
        gap = np.clip((score - self._score(self._without)) / self.temp, -50, 50)
        return self.on[:, None] / (1 + np.exp(gap))

    @staticmethod
    def _score(traces: list[RunningMean]) -> np.ndarray:
        return np.mean([np.log(t.value() + FLOOR) for t in traces], axis=0)


class LearnedControl(nn.Module):
    """Weights from a small network, trained online on the error of the combined prediction: softmax
    over the levels for a mixture, one sigmoid per level for a stack. It never trains the levels."""

    def __init__(
        self, n_levels: int, n_obs: int, n_features: int, structure: str, hidden: int, lr: float
    ):
        super().__init__()
        last = nn.Linear(hidden, n_levels * n_obs)
        nn.init.zeros_(last.weight)  # start with the same weight everywhere
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.Tanh(), last)
        self.shape, self.structure = (n_levels, n_obs), structure
        self.on = np.ones(n_levels, dtype=bool)
        self._optimiser = torch.optim.Adam(self.parameters(), lr=lr)

    def value(self, features: np.ndarray) -> np.ndarray:
        logits = self.net(torch.tensor(features, dtype=torch.float32)).view(self.shape)
        logits = logits.masked_fill(torch.tensor(~self.on)[:, None], -torch.inf)
        self._w = logits.softmax(0) if self.structure == "mixture" else logits.sigmoid()
        return self._w.detach().numpy().astype(np.float64)

    def learn(self, parts: np.ndarray, target: np.ndarray, scale: np.ndarray) -> float:
        """One step for the last `value`. `scale` is the usual squared error per channel, so that a
        noisy channel does not drown the others."""
        unit = np.sqrt(scale)
        parts, target = (
            torch.tensor(a / unit, dtype=torch.float32) for a in (np.asarray(parts), target)
        )
        loss = (((self._w * parts).sum(0) - target) ** 2).mean()
        self._optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self._optimiser.step()
        return loss.item()

    def observe(self, parts, target, without, with_, scale) -> None:
        self.learn(parts, target, scale)


class Levels:
    """Runs all levels on every step, combines them, and tells each one what to learn.

    A level is anything with `step(obs, target) -> prediction`: it takes in the observation, learns
    from the target of its last prediction, and predicts again. `cost` is its compute per step.
    """

    def __init__(self, levels: list, n_obs: int, structure: str, control, names=None, usual=0.002):
        if structure not in ("mixture", "stack"):
            raise ValueError(f"unknown structure {structure!r}")
        self.levels, self.structure, self.control = levels, structure, control
        self.names = names or [str(i) for i in range(len(levels))]
        self.parts = np.zeros((len(levels), n_obs))  # last output of every level
        self.weights = np.zeros_like(self.parts)
        self._errors = np.zeros_like(self.parts)  # last error of every level
        self._usual = RunningMean(n_obs, usual)  # squared error of the combined prediction
        self._started, self._logged = False, []

    @property
    def x(self):
        """State of the most complex level that has one."""
        return next((v.x for v in reversed(self.levels) if hasattr(v, "x")), np.zeros(0))

    def below(self) -> np.ndarray:
        """What a stack predicted before each level added its part. Zero for a mixture."""
        if self.structure == "mixture":
            return np.zeros_like(self.parts)
        gated = self.weights * self.parts
        return np.cumsum(gated, axis=0) - gated

    def step(self, obs: np.ndarray) -> np.ndarray:
        targets = [None] * len(self.levels)
        if self._started:
            without = obs - self.below()
            self._errors = without - self.parts
            final = obs - (self.weights * self.parts).sum(0)
            self._usual.update(final**2)
            self.control.observe(self.parts, obs, without, self._errors, self._usual.value() + 1e-4)
            targets = without
        self.parts = np.stack(
            [
                level.step(obs, target) if on else np.zeros(len(obs))
                for level, target, on in zip(self.levels, targets, self.control.on, strict=True)
            ]
        )
        self._started = True
        self.weights = self.control.value(self._features())
        self._logged.append(self.weights.mean(1))
        return (self.weights * self.parts).sum(0)

    def _features(self) -> np.ndarray:
        """What learned control sees: the state of the most complex level, and every level's last
        error in units of the usual one, cut off at 5. The same for both structures."""
        errors = self._errors / np.sqrt(self._usual.value() + 1e-4)
        return np.concatenate([np.tanh(np.asarray(self.x)), np.clip(errors, -5, 5).ravel()])

    def doubt(self) -> np.ndarray:
        """How far the levels disagree, per channel: the variance of the prediction if the weights
        were chances. High while it is undecided which level is right. Not the same as the usual
        error, which is also high for noise that every level agrees on."""
        w, p = self.weights, self.parts
        if self.structure == "mixture":
            return (w * (p - (w * p).sum(0)) ** 2).sum(0)
        return (w * (1 - w) * p**2).sum(0)

    def switch_off(self, level: int) -> None:
        """Take a level away: from the next step on it is neither run nor heard."""
        self.control.on[level] = False

    def stats(self) -> dict[str, float]:
        """Mean weight of every level since the last call, over all channels."""
        if not self._logged:
            return {}
        mean, self._logged = np.mean(self._logged, axis=0), []
        return {f"weight/{name}": float(w) for name, w in zip(self.names, mean, strict=True)}
