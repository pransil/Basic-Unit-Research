"""Predictors of rising complexity, put together in one of three ways.

mixture   every level predicts the next observation, and a weighted average is taken.
          Weights sum to 1 per channel. Every level learns the observation itself.
stack     every level predicts what the levels below it got wrong, and the corrections are added,
          each times a gate between 0 and 1. Phase 1's "slow + gate x fast" is a stack of two.
greedy    one tool at a time: take the level that lowers the error most, then the one that lowers
          what is left most, until the rest is not worth it. It picks like a mixture and works on
          the remainder like a stack, and the order is found per channel instead of given.

All get the same levels and inputs. Mixture and stack have two kinds of control:

RecordControl    weights follow from each level's track record: its running squared error, kept over
                 several time scales at once. Nothing is trained.
LearnedControl   a small network sets the weights from the current context.

Greedy has GreedyControl, with or without a learned gate on every level in use.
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
        self.cover = np.ones(self.shape, dtype=bool)  # False where a level says nothing
        self._optimiser = torch.optim.Adam(self.parameters(), lr=lr)

    def value(self, features: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
        """`prior`: log weights that the network starts from and corrects. None = all equal."""
        logits = self.net(torch.tensor(features, dtype=torch.float32)).view(self.shape)
        if prior is not None:
            logits = logits + torch.tensor(prior, dtype=torch.float32)
        logits = logits.masked_fill(torch.tensor(~(self.on[:, None] & self.cover)), -torch.inf)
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


class GreedyControl:
    """Keeps, per channel, an ordered list of the levels in use, and tries one change at a time.

    It tracks the error of the whole prediction, and what that error would be if each level were
    added (or taken out, if it is in use). At every check, each channel makes the one change that
    lowers its log error most, if that beats `margin` plus the level's price. A taken-out level earns
    its price back. The price is `lam` for the costliest level, divided by the channel's importance.
    """

    def __init__(
        self,
        n_levels: int,
        n_obs: int,
        costs: list[float],
        check: int,
        margin: float,
        memory: float,
        lam: float,
        importance: list[float] | None = None,
        gate: LearnedControl | None = None,
    ):
        self.place = np.full((n_levels, n_obs), -1)  # position in the order; -1 = waiting
        self.on = np.ones(n_levels, dtype=bool)
        self.check, self.margin, self.gate = check, margin, gate
        matters = np.ones(n_obs) if importance is None else np.asarray(importance, float)
        self._price = lam * np.array(costs, float)[:, None] / (max(costs) or 1.0) / matters
        self._rate, self._steps = 1 / memory, 0
        self._now, self._seen = np.zeros(n_obs), np.zeros(n_obs)
        self._changed = np.zeros((n_levels, n_obs))  # error with each level added or taken out
        self._w = np.zeros((n_levels, n_obs))

    @property
    def used(self) -> np.ndarray:
        return (self.place >= 0) & self.on[:, None]

    def value(self, features: np.ndarray | None) -> np.ndarray:
        self._w = self.used * (1.0 if self.gate is None else self.gate.value(features))
        return self._w

    def observe(self, parts, target, without, with_, scale) -> None:
        if self.gate is not None:
            self.gate.learn(parts * self.used, target, scale)
        error = target - (self._w * parts).sum(0)
        changed = np.where(self.used, error + self._w * parts, error - parts)
        self._seen += self._rate * (1 - self._seen)
        self._now += self._rate * (error**2 - self._now)
        self._changed += self._rate * (changed**2 - self._changed)
        self._steps += 1
        if self._steps % self.check == 0:
            self._change(self._gain())

    def _gain(self) -> np.ndarray:
        """Fall in log error from changing each level, less its price."""
        seen = np.maximum(self._seen, 1e-12)
        fall = np.log(self._now / seen + FLOOR) - np.log(self._changed / seen + FLOOR)
        return np.where(self.used, fall + self._price, fall - self._price)

    def _change(self, gain: np.ndarray) -> None:
        gain = np.where(self.on[:, None], gain, -np.inf)
        best = gain.argmax(0)
        for c in np.flatnonzero(gain.max(0) > self.margin):
            k = best[c]
            self.place[k, c] = -1 if self.place[k, c] >= 0 else self.place[:, c].max() + 1
            self._now[c] = self._seen[c] = 0  # the old record is about another combination
            self._changed[:, c] = 0

    def chance(self) -> np.ndarray:
        """How likely each level belongs in the sum, judging by the record so far."""
        seen = np.maximum(self._seen, 1e-12)
        fall = np.log(self._now / seen + FLOOR) - np.log(self._changed / seen + FLOOR)
        return 1 / (1 + np.exp(np.clip(np.where(self.used, fall, -fall), -50, 50)))


class Levels:
    """Runs all levels on every step, combines them, and tells each one what to learn.

    A level is anything with `step(obs, target) -> prediction`: it takes in the observation, learns
    from the target of its last prediction, and predicts again. `cost` is its compute per step.
    """

    def __init__(
        self,
        levels: list,
        n_obs: int,
        structure: str,
        control,
        names=None,
        usual=0.002,
        sees_state=True,
    ):
        if structure not in ("mixture", "stack", "greedy"):
            raise ValueError(f"unknown structure {structure!r}")
        self.levels, self.structure, self.control = levels, structure, control
        self._sees_state = sees_state
        self.cover = np.stack(  # level by channel: False where a level says nothing (tools.py)
            [getattr(v, "covers", np.ones(n_obs, dtype=bool)) for v in levels]
        )
        self.selector = None  # optional: places tools on channels by utility (selection.py)
        self.last = None  # the last combined prediction
        if not self.cover.all():
            if not hasattr(control, "cover"):
                raise ValueError("levels that cover only some channels need a control that knows")
            control.cover = self.cover
            gate = getattr(control, "gate", None)
            if gate is not None:
                gate.cover = self.cover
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
        """What was predicted before each level added its part. Zero for a mixture. In greedy, a
        level that is not in use comes after all that are."""
        if self.structure == "mixture":
            return np.zeros_like(self.parts)
        gated = self.weights * self.parts
        if self.structure == "greedy":
            place = self.control.place
            earlier = (place[None] >= 0) & ((place[None] < place[:, None]) | (place[:, None] < 0))
            return (earlier * gated[None]).sum(1)
        return np.cumsum(gated, axis=0) - gated

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        """Takes in `obs` and learns to predict `target`, or else the observation itself."""
        target, targets = obs if target is None else target, [None] * len(self.levels)
        if self._started:
            without = target - self.below()
            self._errors = np.where(self.cover, without - self.parts, 0.0)
            final = target - (self.weights * self.parts).sum(0)
            self._usual.update(final**2)
            usual = self._usual.value() + 1e-4
            if hasattr(self.control, "tool_var"):  # each tool's own variance, inf where none
                inf = np.full(len(target), np.inf)
                self.control.tool_var = np.stack(
                    [np.array(getattr(v, "var", inf), float) for v in self.levels]
                )
                self.control.bernoulli = np.array(
                    [getattr(v, "family", "") == "bernoulli" for v in self.levels]
                )
            self.control.observe(self.parts, target, without, self._errors, usual)
            targets = without
            for k, level in enumerate(self.levels):
                if "focus" in vars(level) and hasattr(self.control, "trust"):
                    level.focus = self.control.trust[k]
                    if getattr(level, "seeks", False):
                        level.focus = np.maximum(level.focus, self.control.surprise)
        if self.selector is not None:
            self.selector.observe(obs)
        self.parts = np.stack(
            [
                level.step(obs, to_learn) if on else np.zeros(len(obs))
                for level, to_learn, on in zip(self.levels, targets, self.control.on, strict=True)
            ]
        )
        self._started = True
        self.weights = self.control.value(self._features())
        self._logged.append(self.weights.mean(1))
        self.last = (self.weights * self.parts).sum(0)
        return self.last

    def set_cover(self, level: int, covers: np.ndarray, before: np.ndarray) -> None:
        """While running: level `level` now covers `covers` (it covered `before`)."""
        if not hasattr(self.control, "admit"):
            raise ValueError("changing what a level covers needs a control that can admit it")
        gained, lost = np.flatnonzero(covers & ~before), np.flatnonzero(before & ~covers)
        if len(gained):
            self.control.admit(level, gained)
        if len(lost):
            self.control.retire(level, lost)
        self.cover = self.control.cover
        gate = getattr(self.control, "gate", None)
        if gate is not None:
            gate.cover = self.cover

    def _features(self) -> np.ndarray:
        """What learned control sees: every level's last error in units of the usual one, cut off at
        5, and (if `sees_state`) the state of the most complex level."""
        errors = np.clip(self._errors / np.sqrt(self._usual.value() + 1e-4), -5, 5).ravel()
        if not self._sees_state:
            return errors
        return np.concatenate([np.tanh(np.asarray(self.x)), errors])

    def doubt(self) -> np.ndarray:
        """How far the levels disagree, per channel: the variance of the prediction if the weights
        were chances. High while it is undecided which level is right. Not the same as the usual
        error, which is also high for noise that every level agrees on. Where the control earns
        trust from evidence (trust.py), that is used, and not what a learned gate made of it."""
        w, p = self.weights, self.parts
        if self.structure == "mixture":
            w = getattr(self.control, "ahead", w)
            return (w * (p - (w * p).sum(0)) ** 2).sum(0)
        if self.structure == "greedy":
            w = self.control.chance()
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
