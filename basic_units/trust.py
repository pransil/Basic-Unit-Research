"""Trust in tools that can move within a few steps, learned as a chain of hidden states.

The idea: at any moment one tool is the right one for a channel, and now and then that changes. Each
tool has a usual error for the times when it is right. So a single step says a lot: an error five
times the usual is strong evidence that this is no longer the right tool, and a run of small errors
by another shows which one is. Averages over the last hundred steps cannot move that fast.

Nothing here is given in advance. The usual errors, how often each tool stops being the right one,
and which tool then follows are all learned along the way, each step counting for a tool as much as
it was trusted (online expectation-maximisation for a hidden Markov model).
"""

from __future__ import annotations

from collections import deque
from math import lgamma, log, pi

import numpy as np
import torch

from basic_units.heralds import Heralds
from basic_units.levels import FLOOR, LearnedControl, Levels
from basic_units.units.predict import VAR_FLOOR

SCORINGS = ("usual", "own", "cells")


class OwnHistory:
    """Predicts every channel from its own last `order` values: the tool for a sequential pattern.
    Recursive least squares, one small model per channel.

    `focus` says how much to learn from the coming target, per channel: 1 = fully, 0 = not at all.
    A tool that only learns where it is trusted becomes good at its own job, instead of settling for
    a compromise between that and what other tools are for. With `seeks`, it also learns from every
    step that surprised the tool in charge, trusted or not: it looks for work that nobody does."""

    focus = 1.0  # learn fully, unless somebody says otherwise

    def __init__(self, n_obs: int, order: int, ridge: float, seeks: bool = False):
        n = order + 1
        self._p = np.tile(np.eye(n) / ridge, (n_obs, 1, 1))
        self._w, self._x = np.zeros((n_obs, n)), np.zeros((n_obs, n))
        self._x[:, -1] = 1  # constant
        self._started, self.focus, self.seeks = False, np.ones(n_obs), seeks
        self.cost = 4 * n_obs * n * n

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        target = obs if target is None else target
        x = self._x
        if self._started:
            px = np.einsum("cij,cj->ci", self._p, x)
            focus = np.broadcast_to(self.focus, len(x))
            gain = (focus / (1 + focus * (x * px).sum(1)))[:, None] * px
            self._w += gain * (target - (x * self._w).sum(1))[:, None]
            self._p -= gain[:, :, None] * px[:, None, :]
        x[:, 1:-1] = x[:, :-2].copy()
        x[:, 0], self._started = obs, True
        return (x * self._w).sum(1)


class Nothing:
    """Predicts 0. Among tools for what is left, it stands for leaving it at that."""

    cost = 0

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        return np.zeros(len(obs))


class Rest:
    """One more round: the second layer predicts what the first got wrong, and is added to it. With
    `Nothing` among its tools, it only speaks where that has helped. The first layer does not know
    about the second, so it learns the whole job. `first` may have two layers itself."""

    def __init__(self, first: Levels | Rest, second: Levels):
        self.first, self.second, self._last = first, second, None

    def step(self, obs: np.ndarray) -> np.ndarray:
        left = None if self._last is None else obs - self._last
        self._last = self.first.step(obs)
        return self._last + self.second.step(obs, left)

    @property
    def x(self):
        return self.first.x

    @property
    def weights(self) -> np.ndarray:
        return self.first.weights

    @property
    def control(self):
        return self.first.control

    def doubt(self) -> np.ndarray:
        return self.first.doubt() + self.second.doubt()

    def switch_off(self, level: int) -> None:
        self.first.switch_off(level)

    def stats(self) -> dict[str, float]:
        rest = self.second.stats()
        return self.first.stats() | {k.replace("weight/", "rest/"): v for k, v in rest.items()}


RANDOM, DISAGREE, FALLING = 0, 1, 2


class Kinds:
    """Sorts the error of every channel into one of three kinds, each asking for something else.

    FALLING    it is lower than it was, by more than chance explains: keep learning
    DISAGREE   the tools predict different things, and that is a good part of the error: look again,
               or act to find out
    RANDOM     the tools agree and nothing improves. That does not prove chance: it means that none
               of these tools can do better yet
    """

    def __init__(self, n_obs: int, block: int = 500, blocks: int = 16, share: float = 0.1):
        """Errors are averaged over blocks of steps. How much the blocks differ among themselves
        shows how far chance goes, also where good and bad phases take turns."""
        self._block, self.share, self._n = block, share, 0
        self._error, self._doubt = np.zeros(n_obs), np.zeros(n_obs)
        self._errors, self._doubts = deque(maxlen=blocks), deque(maxlen=blocks)

    def update(self, square: np.ndarray, doubt: np.ndarray) -> None:
        """Squared error of the last prediction, and the doubt there was about it."""
        self._n += 1
        self._error += square / self._block
        self._doubt += doubt / self._block
        if self._n % self._block == 0:
            self._errors.append(self._error)
            self._doubts.append(self._doubt)
            self._error, self._doubt = np.zeros_like(square), np.zeros_like(square)

    def verdict(self) -> np.ndarray:
        """One kind per channel. Nothing is called falling before there are 6 blocks."""
        if not self._errors:
            return np.full(len(self._error), DISAGREE)
        errors = np.array(self._errors)
        out = np.where(np.mean(self._doubts, 0) > self.share * errors.mean(0), DISAGREE, RANDOM)
        if len(errors) < 6:
            return out
        half = len(errors) // 2
        before, recent = errors[:half], errors[half:]
        unsure = np.sqrt(before.var(0, ddof=1) / len(before) + recent.var(0, ddof=1) / len(recent))
        fall = before.mean(0) - recent.mean(0)
        return np.where(fall > np.maximum(3 * unsure, 0.02 * before.mean(0)), FALLING, out)


class TrustControl:
    """One chain per channel, with the tools as its states.

    memory   steps over which a tool's usual error is learned, counting only the steps it was trusted
    hold     first guess of how many steps a tool stays the right one
    tails    how little an outlier may say: degrees of freedom of Student's t. 2 = very little, 100
             = almost a normal distribution, where it is proof. Every tool uses the one that has fitted
             its own errors best, per channel
    gate     optional LearnedControl: a small network that can shift the trust by context
    heralds  optional: finds flashes that announce a change (heralds.py)
    cover    optional, tool by channel: False where a tool says nothing (tools.py). It never gets
             trust there, and its error there is not heard
    scoring  how a tool's last prediction is heard (architecture review P1):
             usual   Student's t around its usual error while trusted (as before)
             own     a tool with a variance of its own (`tool_var`, finite) by that Gaussian, its
                     variance times a calibration factor learned from its errors. A Bernoulli tool
                     (`bernoulli`) is a Gaussian of variance p (1 - p)
             cells   as own, but on a channel that has shown at most `values` values (rounded to
                     3 decimals) after `warmup` steps, by the chance each tool gave the cell of the
                     observed value (cells end half way between values). A Bernoulli tool gives
                     p to the cell of 1. Every chance is mixed with `floor` spread over the cells
    Whatever the scoring, `logp` keeps the log chance (or density) of the last target under
    every tool as "cells" sees it, and `top` the chance of the highest cell, for reports.
    """

    def __init__(
        self,
        n_tools: int,
        n_obs: int,
        memory: float,
        hold: float,
        tails: list[float],
        gate: LearnedControl | None = None,
        heralds: Heralds | None = None,
        cover: np.ndarray | None = None,
        scoring: str = "usual",
        floor: float = 1e-3,
        values: int = 16,
        warmup: int = 100,
    ):
        if scoring not in SCORINGS:
            raise ValueError(f"unknown scoring {scoring!r} (known: {list(SCORINGS)})")
        shape = (n_tools, n_obs)
        self.scoring, self.floor, self._most, self._warmup = scoring, floor, values, warmup
        self.tool_var = np.full(shape, np.inf)  # set by Levels before every observe
        self.bernoulli = np.zeros(n_tools, dtype=bool)
        self.calibration = np.ones(shape)
        self._values: list[set | None] = [set() for _ in range(n_obs)]
        self._edges: list[np.ndarray | None] = [None] * n_obs
        self._seen = 0
        self.discrete = np.zeros(n_obs, dtype=bool)
        self.logp = np.zeros(shape)
        self.top = np.full(shape, np.nan)
        self.memory, self.hold, self.gate, self.heralds = memory, hold, gate, heralds
        self._tails = np.array(tails, float)[:, None, None]
        self.on = np.ones(n_tools, dtype=bool)
        self.surprise = np.zeros(n_obs)  # from 0 to 1: how unusual the last error was
        self.cover = np.ones(shape, dtype=bool) if cover is None else cover  # sets the trust
        self._pairs: np.ndarray | None = None
        self._square = np.zeros((len(tails), *shape))  # tail, tool, channel
        self._fit, self._count = np.zeros_like(self._square), np.zeros(shape)
        self._scale = np.ones(n_obs)
        self._norm = np.array(  # makes the tails comparable: each density adds up to 1
            [lgamma((v + 1) / 2) - lgamma(v / 2) - log(v) / 2 for v in tails]
        )[:, None, None]
        self._moves = np.zeros((n_tools, n_tools, n_obs))  # from, to: how often it happened
        self._time = np.zeros(shape)  # steps spent with each tool

    @property
    def cover(self) -> np.ndarray:
        return self._cover

    @cover.setter
    def cover(self, value) -> None:
        """Before the first step only: trust starts equal among the tools that cover a channel."""
        value = np.asarray(value, bool)
        if value.shape != (len(self.on), len(self.surprise)) or not value.any(0).all():
            raise ValueError("cover: one row per tool, and every channel needs a tool")
        self._cover = value
        self.trust = value / value.sum(0)  # in hindsight: after the last error was seen
        self.ahead = self.trust.copy()  # for the next step, before its error is seen

    def admit(self, tool: int, channels, share: float = 0.05) -> None:
        """While running: let `tool` cover `channels` from now on, starting with this share of the
        trust there. What it is known for there is still learned from the evidence."""
        self._cover[tool, channels] = True
        self.trust[tool, channels] = share
        self.trust[:, channels] /= self.trust[:, channels].sum(0)
        self._pairs = None

    def retire(self, tool: int, channels) -> None:
        """While running: `tool` no longer covers `channels`."""
        self._cover[tool, channels] = False
        self.trust[tool, channels] = 0.0
        self._pairs = None

    def _sizes(self) -> np.ndarray:
        """Usual squared error per tail, tool and channel. The first guess, the usual error of the
        whole prediction, counts as two steps."""
        return (self._square + 2 * self._scale) / (self._count + 2) + FLOOR

    @property
    def usual(self) -> np.ndarray:
        """Usual squared error of each tool while it is the right one, outliers counted for less."""
        return self._best(self._sizes())

    def _best(self, values: np.ndarray) -> np.ndarray:
        return np.take_along_axis(values, self._fit.argmax(0)[None], axis=0)[0]

    def leaves(self) -> np.ndarray:
        """Chance per step that a tool stops being the right one. The first guess counts as one
        change."""
        usual = (self._moves.sum(1) + 1) / (self._time + self.hold)
        return usual if self.heralds is None else self.heralds.leaves(usual)

    def _follows(self) -> np.ndarray:
        """From, to: which tool comes next when one stops being right. Zero on the diagonal."""
        n = len(self.on)
        to = (self._moves + 1 / n) * (1 - np.eye(n))[:, :, None] * self._usable()[None]
        return to / np.maximum(to.sum(1, keepdims=True), 1e-300)

    def _usable(self) -> np.ndarray:
        """Tool by channel: switched on, and covering the channel."""
        return self.on[:, None] & self.cover

    def _joint(self) -> np.ndarray:
        """From, to: the chance of every pair for the last step and the next one."""
        leave = self.leaves() if len(self.on) > 1 else np.zeros_like(self.trust)
        follows = self._follows()
        leave = leave * (follows.sum(1) > 0)  # with no other tool for the channel, nothing changes
        stay = np.eye(len(self.on))[:, :, None] * (self.trust * (1 - leave))[:, None]
        return stay + (self.trust * leave)[:, None] * follows

    def observe(self, parts, target, without, errors, scale) -> None:
        """The errors that every tool made on its own, tool by channel, have come in."""
        if self.gate is not None:
            self.gate.learn(parts, target, scale)
        self._scale, square, tails = np.asarray(scale, float), errors**2, self._tails
        sizes = self._sizes()
        every = -(tails + 1) / 2 * np.log1p(square / (tails * sizes)) - np.log(sizes) / 2
        every += self._norm
        fits = self._best(every)
        if parts is not None:
            self._learn_values(target)
            fits = self._own(parts, target, errors, sizes, fits)
        heard = np.where(self._usable(), fits, -np.inf)  # what a tool did not cover is not heard
        ahead = self._joint() if self._pairs is None else self._pairs
        expected, came = (ahead.sum(0) * self._best(sizes)).sum(0), (ahead.sum(0) * square).sum(0)
        self.surprise = came / (came + 10 * expected)
        joint = ahead * np.exp(heard - heard.max(0))[None]
        joint /= joint.sum((0, 1))
        self.trust = joint.sum(0)
        stays = np.eye(len(self.on), dtype=bool)
        self._moves += np.where(stays[:, :, None], 0, joint)
        self._time += joint.sum(1)
        fade = 1 - self.trust / self.memory  # only as fast as new evidence comes in
        less = (tails + 1) / (tails + square / sizes)  # an outlier counts for less
        self._square = self._square * fade + self.trust * less * square
        self._fit = self._fit * fade + self.trust * every
        if self.heralds is not None:
            self.heralds.observe(target, self.trust, fits)
        self._count = self._count * fade + self.trust

    # ------------------------------------------------------------ scoring by own distributions

    def _learn_values(self, target: np.ndarray) -> None:
        """Which channels take few values, found from the stream itself."""
        self._seen += 1
        for c, y in enumerate(np.round(np.asarray(target, float), 3)):
            seen = self._values[c]
            if seen is None or y in seen:
                continue
            seen.add(float(y))
            if len(seen) > self._most:
                self._values[c], self._edges[c] = None, None
            else:
                u = np.sort(list(seen))
                self._edges[c] = np.concatenate([[-np.inf], (u[1:] + u[:-1]) / 2, [np.inf]])
        ready = self._seen >= self._warmup
        self.discrete = np.array([ready and v is not None for v in self._values])

    def _own(self, parts, target, errors, sizes, fits) -> np.ndarray:
        """Log chance (or density) of the target under every tool, as `scoring` says. Sets `logp`
        and `top` for reports, and learns the calibration of every own variance."""
        parts, target = np.asarray(parts, float), np.asarray(target, float)
        nu = self._best(np.broadcast_to(self._tails, self._square.shape))
        t_density = fits - 0.5 * log(pi)
        own = np.isfinite(self.tool_var)
        raw = np.maximum(np.where(own, self.tool_var, 1.0), VAR_FLOOR)
        var = raw * self.calibration
        gauss = -0.5 * np.log(2 * pi * var) - errors**2 / (2 * var)
        density = np.where(own, gauss, t_density)
        logp, top = density.copy(), np.full_like(density, np.nan)
        bern, usual = self.bernoulli[:, None] & own, self._best(sizes)
        for c in np.flatnonzero(self.discrete):
            edges = self._edges[c]
            i = int(np.clip(np.searchsorted(edges, target[c]) - 1, 0, len(edges) - 2))
            lo, hi, top_lo = edges[i], edges[i + 1], edges[-2]
            m = parts[:, c]
            s_own, s_t = np.sqrt(var[:, c]), np.sqrt(usual[:, c])

            def mass(a, b, m=m, s_own=s_own, s_t=s_t, c=c):
                g = _normal_cdf((b - m) / s_own) - _normal_cdf((a - m) / s_own)
                t = _t_cdf((b - m) / s_t, nu[:, c]) - _t_cdf((a - m) / s_t, nu[:, c])
                return np.where(own[:, c], g, t)

            p, p_top = mass(lo, hi), mass(top_lo, np.inf)
            chance = np.clip(parts[:, c], 0.0, 1.0)
            one = lo < 1 <= hi
            p = np.where(bern[:, c], chance if one else 1 - chance if lo < 0 <= hi else 0.0, p)
            p_top = np.where(bern[:, c], chance, p_top)
            cells = len(edges) - 1
            logp[:, c] = np.log((1 - self.floor) * np.clip(p, 0, 1) + self.floor / cells)
            top[:, c] = p_top
        self.logp, self.top = logp, top
        rate = 1 / self.memory
        ratio = np.minimum(errors**2 / raw, 100.0)
        self.calibration = np.where(
            own, self.calibration + rate * (ratio - self.calibration), self.calibration
        )
        if self.scoring == "usual":
            return fits
        return density if self.scoring == "own" else logp

    def value(self, features: np.ndarray | None) -> np.ndarray:
        usable = self._usable()
        self.trust = self.trust * usable
        total = self.trust.sum(0)
        self.trust = np.where(
            total > 0, self.trust / np.maximum(total, 1e-300), usable / usable.sum(0)
        )
        self._pairs = self._joint()  # kept: the next error is weighed against it
        self.ahead = self._pairs.sum(0)
        if self.gate is None:
            return self.ahead
        self.gate.on, self.gate.cover = self.on, self.cover
        return self.gate.value(features, np.log(self.ahead + 1e-9))


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return torch.special.ndtr(torch.as_tensor(np.asarray(x, float))).numpy()


def _t_cdf(x: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Student's t CDF for 2 and 5 degrees of freedom (closed forms); a normal for any other."""
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore"):
        two = 0.5 + x / (2 * np.sqrt(2 + x**2))
        th = np.arctan(x / np.sqrt(5))
        five = 0.5 + (th + np.sin(th) * np.cos(th) * (1 + 2 / 3 * np.cos(th) ** 2)) / pi
    two = np.where(np.isinf(x), (np.sign(x) + 1) / 2, two)
    return np.where(nu == 2, two, np.where(nu == 5, five, _normal_cdf(x)))
