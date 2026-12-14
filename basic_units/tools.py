"""The new units (units/*.py, each `step(obs) -> Prediction`) as tools of the router.

A tool of the router predicts every channel. A new unit is built for some kinds of channel only: the
lookup table for the ball, the counting model for the lamps, the pairer for channels that flash. So
each tool says which channels it `covers`, and the router (trust.py, levels.py) gives it no weight
and counts no error anywhere else. Where it covers nothing it returns 0.

Every new unit learns the observation itself, whatever target the router hands it, as the tools of
the first round of a mixture do anyway. Channels are chosen by group name (generator.layout), with
* allowed, and a group the world does not have is skipped.

lookup   lookup table on the ball's cell over the last `history` steps     -> retina
counts   counting model on the lamps' symbols, depth `depth`               -> lamps
bank     decay bank fed by the channels in `feed`, predicting every channel
change   one changepoint detector per channel                              -> level-like channels
pairer   cue-effect pairer (a hazard unit per ordered pair) on `watch`    -> the same channels
"""

from __future__ import annotations

from collections.abc import Callable
from fnmatch import fnmatch

import numpy as np

from basic_units.units.change import ChangeDetector
from basic_units.units.counts import CountModel
from basic_units.units.decay_bank import DecayBank, log_taus
from basic_units.units.lookup import LookupTable
from basic_units.units.pairer import Pairer
from basic_units.units.predict import Prediction
from basic_units.units.symbols import Symbolizer

UNITS = ("lookup", "counts", "bank", "change", "pairer")


class UnitTool:
    """unit  anything with `step(x) -> Prediction`
    feed  channels handed to the unit (None = the whole observation)
    out   the channel of every row of the unit's prediction
    keep  the channels of `out` that the tool covers (default: all of them)"""

    def __init__(
        self,
        unit,
        n_obs: int,
        feed: list[int] | None,
        out: list[int],
        keep: list[int] | None = None,
    ):
        self.unit, self.feed, self.out = unit, feed, np.asarray(out, int)
        keep = set(out if keep is None else keep)
        self._rows = np.array([c in keep for c in out], dtype=bool)
        self.covers = np.zeros(n_obs, dtype=bool)
        self.covers[self.out[self._rows]] = True
        self.var = np.full(n_obs, np.inf)  # the unit's own variance, inf where it says nothing
        self.cost = getattr(unit, "cost", 0)

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        obs = np.asarray(obs, float)
        if not len(self.out):  # the world has none of the channels this unit is for
            return np.zeros(len(obs))
        p = self.unit.step(obs if self.feed is None else obs[self.feed])
        mean = np.zeros(len(obs))
        cs = self.out[self._rows]
        mean[cs] = p.mean[self._rows]
        self.var[cs] = p.var[self._rows]
        return mean


class PerChannel:
    """One unit per channel, each seeing only its own channel."""

    def __init__(self, make: Callable[[], object], n: int):
        self.units = [make() for _ in range(n)]
        self.cost = sum(getattr(u, "cost", 0) for u in self.units)

    def step(self, obs: np.ndarray) -> Prediction:
        ps = [u.step(obs[i : i + 1]) for i, u in enumerate(self.units)]
        return Prediction(np.concatenate([p.mean for p in ps]), np.concatenate([p.var for p in ps]))


def pick(patterns: list[str], groups: dict[str, slice]) -> list[int]:
    """Channels of every group whose name matches one of `patterns`, in the order of the stream."""
    names = [g for g in groups if any(fnmatch(g, p) for p in patterns)]
    return sorted({c for g in names for c in range(groups[g].start, groups[g].stop)})


def make_unit_tool(name: str, cfg: dict, groups: dict[str, slice], n_obs: int) -> UnitTool:
    """The tool `name` with the settings of `levels.units.<name>`."""
    if name not in UNITS:
        raise ValueError(f"unknown unit {name!r} (known: {list(UNITS)})")
    u = cfg["levels"]["units"][name]
    if name == "lookup":
        cs = pick(u["groups"], groups)
        symbols = Symbolizer(slice(0, len(cs)), None)
        return UnitTool(LookupTable(len(cs), symbols, history=u["history"]), n_obs, cs, cs)
    if name == "counts":
        cs = pick(u["groups"], groups)
        symbols = Symbolizer(None, slice(0, len(cs)), bins=u["bins"])
        return UnitTool(CountModel(len(cs), symbols, depth=u["depth"]), n_obs, cs, cs)
    if name == "bank":
        cs, feed = pick(u["groups"], groups), pick(u["feed"], groups)
        taus = log_taus(1, u["longest"], u["taus"])
        bank = DecayBank(n_obs, taus, targets=cs, inputs=feed, order=u["order"])
        return UnitTool(bank, n_obs, None, cs)
    if name == "change":
        cs = pick(u["groups"], groups)
        settings = {"hazard": u["hazard"], "max_run": u["max_run"]}
        return UnitTool(PerChannel(lambda: ChangeDetector(1, **settings), len(cs)), n_obs, cs, cs)
    cs = pick(u["watch"], groups)
    return UnitTool(Pairer(n_obs, cs, threshold=u["threshold"]), n_obs, None, cs)
