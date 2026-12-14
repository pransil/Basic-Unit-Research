"""The models compared in SPEC §4.5, assembled from the units.

M0   slow unit alone
M1   slow unit + fast unit with a fixed decay, weighed by the reliability gate
M2   the same, but memories decay by credit: they last while they keep helping
M3   the same as M2, but the gate is learned
+P   any of them with `precision.learn`: errors are weighed by a learned precision per channel

mix, stack                   levels of rising complexity, combined by their track record (levels.py)
mix_learned, stack_learned   the same, with the weights set by a small network
greedy, greedy_learned       levels added one at a time, each where it helps most (levels.py)
combined, combined_learned   a mixture whose trust in each level can move in a few steps (trust.py)

Any of these may have the new units among its levels (tools.py): lookup, counts, bank, change,
pairer. Each says something about some channels only, and gets no weight on the others.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from basic_units import eval as ev
from basic_units import registry
from basic_units.heralds import Heralds
from basic_units.levels import (
    GreedyControl,
    LearnedControl,
    Levels,
    RecordControl,
    RunningAverage,
)
from basic_units.selection import Selector
from basic_units.tools import UNITS, make_group_tool, make_unit_tool
from basic_units.trust import Nothing, OwnHistory, Rest, TrustControl
from basic_units.units import precision as precision_module
from basic_units.units import slow as slow_module
from basic_units.units.fast import FastUnit
from basic_units.units.gate import LearnedGate, ReliabilityGate, RunningMean
from basic_units.units.precision import Precision
from basic_units.units.slow import SlowUnit
from basic_units.utils.runs import runs_root
from basic_units.world.generator import layout


class FastSlow:
    """prediction = slow prediction + gate * fast read.

    The fast unit stores the slow unit's error whenever that error is surprising. The slow unit
    learns from its own error only, so adding the fast unit never changes it.
    """

    def __init__(self, slow, cfg: dict, n_obs: int, decay: str, gate: str = "reliability"):
        f = cfg["fast"]
        self.slow, self.kind, self.relative = slow, f["key"], f["threshold"] == "relative"
        if self.kind not in ("hidden", "obs", "error") or f["threshold"] not in (
            "fixed",
            "relative",
        ):
            raise ValueError(f"unknown fast.key {f['key']!r} or fast.threshold {f['threshold']!r}")
        if f["credit"] not in ("exact", "first_order"):
            raise ValueError(f"unknown fast.credit {f['credit']!r}")
        if f["key_cut"] and self.kind != "error":
            raise ValueError("fast.key_cut needs fast.key=error")
        self.theta, self.credit, self.cut = f["theta_write"], f["credit"], f["key_cut"]
        self._recent = deque([np.zeros(n_obs)] * f["key_window"], maxlen=f["key_window"])
        n_key = len(slow.x) if self.kind == "hidden" else n_obs * f["key_window"]
        bank = ("capacity", "temp", "s_min", "gamma", "beta", "lam", "min_share")
        self.fast = FastUnit(n_key, n_obs, decay=decay, **{k: f[k] for k in bank})
        g = cfg["gate"]
        if gate == "learned":
            n_features = len(slow.x) + 2 * n_obs
            self.gate = LearnedGate(n_features, n_obs, g["hidden"], g["lr"], g["per_channel"])
        else:
            self.gate = ReliabilityGate(n_obs, g["rate"], g["per_channel"])
        self._usual = RunningMean(n_obs, f["usual_rate"])  # squared error of the slow unit
        self.writes = 0
        self._query: np.ndarray | None = None  # None when the context holds nothing to go by
        self._started = False
        self._logged: dict[str, list[float]] = {"gate": [], "surprise": []}

    def step(self, obs: np.ndarray) -> np.ndarray:
        error = fast_error = np.zeros(len(obs))
        if self._started:
            error = obs - self.slow_prediction
            fast_error = error - self._read
            self._learn(error, fast_error)
        self.slow_prediction = self.slow.step(obs)
        self._query = self._key(obs, error)
        self._started = True
        self._read = self.fast.stay_silent() if self._query is None else self.fast.read(self._query)
        self._g = self.gate.value(self._features(error, fast_error))
        self._logged["gate"].append(self._g.mean())
        return self.slow_prediction + self._g * self._read

    def doubt(self) -> np.ndarray:
        """That of the levels below, and how undecided the gate is about what the fast unit says."""
        return self.slow.doubt() + self._g * (1 - self._g) * self._read**2

    def _features(self, error: np.ndarray, fast_error: np.ndarray) -> np.ndarray:
        """What a learned gate sees: the slow unit's state and the last errors of slow alone and of
        slow + fast, in units of the usual error and cut off at 5 (SPEC §4.3)."""
        recent = np.concatenate([error, fast_error]) / np.sqrt(np.tile(self._scale(), 2))
        return np.concatenate([np.tanh(np.asarray(self.slow.x)), np.clip(recent, -5, 5)])

    def _learn(self, error: np.ndarray, fast_error: np.ndarray) -> None:
        """The target of the last prediction has arrived. `error` is the slow unit's, `fast_error`
        that of slow + the whole fast read."""
        if self.fast.decay == "credit" and len(self.fast):
            self.fast.assign_credit(self._gains(error))
        if self.fast.share.any():  # a silent bank says nothing about how good its answers are
            self.gate.update(error, fast_error, self._scale())
        self.fast.fade()
        surprise = self._surprise(error)
        if surprise > self.theta and self._query is not None:
            self.fast.write(self._query, error)
            self.writes += 1
        self._usual.update(error**2)
        self._logged["surprise"].append(surprise)

    def _gains(self, error: np.ndarray) -> np.ndarray:
        """How much worse the last prediction would have been without each memory. Errors are
        squared, divided by what is usual for their channel, and summed, so 1 is one channel's
        ordinary error. That puts credit on the scale its decay formula needs (softplus).

        "first_order" replaces the second prediction by the slope of the error in each memory's
        strength, times that strength (SPEC §9.4)."""
        g, scale = self._g, self._scale()
        if self.credit == "first_order":
            return 2 * self.fast.contributions() @ (g * (error - g * self._read) / scale)
        without = ((error - g * self.fast.leave_one_out()) ** 2 / scale).sum(1)
        return without - ((error - g * self._read) ** 2 / scale).sum()

    def _scale(self) -> np.ndarray:
        """The usual squared error per channel: the slow unit's own estimate if it learns precision,
        else a running mean, with 1 for channels that have no record yet."""
        learned = getattr(self.slow, "variance", None)
        if learned is not None:
            return learned + 1e-6
        usual = self._usual.value()
        return np.where(usual > 0, usual, 1.0) + 1e-6

    def _surprise(self, error: np.ndarray) -> float:
        """Mean squared error, in raw units or relative to what is usual for each channel."""
        return float(np.mean(error**2 / self._scale() if self.relative else error**2))

    def _key(self, obs: np.ndarray, error: np.ndarray) -> np.ndarray | None:
        """The context a memory is stored and looked up by (SPEC §9.3).

        With `key_cut`, an error key keeps only the part of each error beyond that many times its
        usual size. If nothing is left, nothing led up to this moment: the key is None, and the bank
        neither stores nor recalls. Otherwise events that come out of nowhere would be filed under
        "nothing happened" and recalled all the time.
        """
        if self.kind == "hidden":
            return np.tanh(np.asarray(self.slow.x))
        if self.kind == "obs":
            self._recent.appendleft(obs)
            return np.concatenate(self._recent)
        sigmas = error / np.sqrt(self._scale())
        self._recent.appendleft(np.sign(sigmas) * np.maximum(np.abs(sigmas) - self.cut, 0))
        key = np.concatenate(self._recent)
        return key if key.any() or not self.cut else None

    def stats(self) -> dict[str, float]:
        out = {"fast/live": len(self.fast), "fast/writes": self.writes}
        out |= {f"fast/{k}": float(np.mean(v)) for k, v in self._logged.items() if v}
        self._logged = {k: [] for k in self._logged}
        return out | (self.slow.stats() if hasattr(self.slow, "stats") else {})


# ---------------------------------------------------------------- building


class SlowReplay:
    """A slow unit's recorded predictions and states. It never depends on the fast unit, so sweeps
    over the fast unit can reuse one recording per seed instead of training it every time."""

    def __init__(self, predictions: np.ndarray, states: np.ndarray, variances: np.ndarray | None):
        self._rows = iter(zip(predictions, states, strict=True))
        self._variances = None if variances is None else iter(variances)
        self.x, self.variance = states[0], None

    def step(self, obs: np.ndarray) -> np.ndarray:
        prediction, self.x = next(self._rows)
        if self._variances is not None:
            self.variance = next(self._variances)
        return prediction


def _recorded(slow: SlowUnit, cfg: dict, obs: np.ndarray) -> SlowReplay:
    """Replay `slow` on this exact stream, recording it first if that has not been done. The cache
    key covers everything that decides the outcome: settings, stream, initial weights, code."""
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    digest.update(obs.tobytes())
    digest.update(b"".join(p.detach().numpy().tobytes() for p in slow.parameters()))
    for module in (slow_module, precision_module):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(torch.__version__.encode())
    path = runs_root().parent / "cache" / f"slow-{digest.hexdigest()[:16]}.npz"
    if not path.exists():
        rows = [(slow.step(o), slow.x.numpy().copy(), slow.variance) for o in obs]
        arrays = {
            "predictions": np.stack([r[0] for r in rows]),
            "states": np.stack([r[1] for r in rows]),
        }
        if slow.variance is not None:
            arrays["variances"] = np.stack([r[2] for r in rows])
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part.npz")
        np.savez(part, **arrays)
        part.rename(path)  # another process may have finished first; the contents are the same
    with np.load(path) as f:
        return SlowReplay(f["predictions"], f["states"], f.get("variances"))


def _slow(cfg: dict, n_obs: int, **changes) -> SlowUnit:
    p = cfg["precision"]
    precision = Precision(n_obs, p["lr"], p["prior"], p["power"]) if p["learn"] else None
    return SlowUnit(n_obs, **{**cfg["slow"], **changes}, precision=precision)


def unit_tool(name: str, cfg: dict, groups: dict, n_obs: int):
    """A new unit as a tool: on the groups of `levels.units`, or placed by utility if `select`."""
    if cfg["levels"]["select"]:
        return make_group_tool(name, cfg, groups, n_obs)
    return make_unit_tool(name, cfg, groups, n_obs)


def _make_levels(use: list[str], cfg: dict, n_obs: int) -> list:
    c = cfg["levels"]
    groups = layout(cfg["world"]) if set(use) & set(UNITS) else {}
    if groups and max(g.stop for g in groups.values()) != n_obs:
        raise ValueError("the world in the config does not have the channels of the stream")

    def own_history(**kind) -> OwnHistory:
        tool = OwnHistory(n_obs, c["order"], cfg["linear_ar"]["ridge"], **kind)
        if not c["focus"]:
            del tool.focus  # so nobody tells it what it was trusted with
        return tool

    make = {
        "nothing": Nothing,
        "persistence": ev.Persistence,
        "mean": lambda: RunningAverage(n_obs, c["mean_rate"]),
        "sequence": own_history,
        "seeker": lambda: own_history(seeks=True),
        "linear": lambda: ev.LinearAR(n_obs, c["order"], cfg["linear_ar"]["ridge"]),
        "small": lambda: _slow(cfg, n_obs, hidden=c["small_hidden"]),
        "full": lambda: _slow(cfg, n_obs),
    } | {name: (lambda name=name: unit_tool(name, cfg, groups, n_obs)) for name in UNITS}
    if unknown := set(use) - set(make):
        raise ValueError(f"unknown level {sorted(unknown)} (known: {list(make)})")
    # the full unit is made first, so its random start does not depend on the other levels
    made = {level: make[level]() for level in sorted(use, key=lambda level: level != "full")}
    return [made[level] for level in use]


def _trust(use: list[str], cfg: dict, n_obs: int, learned: bool, heralds: bool) -> TrustControl:
    c = cfg["levels"]
    settings, gate = dict(c["trust"]), None
    signs = settings.pop("heralds")
    if learned:
        gate = _learned_control("mixture", use, cfg, n_obs)
    finder = Heralds(len(use), n_obs, **signs) if signs and heralds else None
    return TrustControl(len(use), n_obs, **settings, gate=gate, heralds=finder)


def _learned_control(structure: str, use: list[str], cfg: dict, n_obs: int) -> LearnedControl:
    c, n = cfg["levels"], len(use)
    state = cfg["slow"]["hidden"] if "full" in use else c["small_hidden"]
    state = state if {"full", "small"} & set(use) and c["sees_state"] else 0
    return LearnedControl(n, n_obs, state + n * n_obs, structure, c["hidden"], c["lr"])


def _build_levels(name: str, cfg: dict, n_obs: int) -> Levels | Rest:
    c, learned, kind = cfg["levels"], name.endswith("_learned"), name.removesuffix("_learned")
    use = c["use"]
    levels = _make_levels(use, cfg, n_obs)
    if kind == "combined":
        control = _trust(use, cfg, n_obs, learned, heralds=True)
        sees = {"sees_state": c["sees_state"]}
        first = Levels(levels, n_obs, "mixture", control, names=use, **sees)
        if c["select"]:
            groups = {g: list(range(s.start, s.stop)) for g, s in layout(cfg["world"]).items()}
            sel = dict(c["select"])
            if isinstance(sel.get("start"), str):  # "registry", or the path of a record
                root = registry.ROOT if sel["start"] == "registry" else sel["start"]
                sel["start"] = registry.start(root)
            first.selector = Selector(first, groups, **sel)
        if not c["rest"]:
            return first
        more, whole = ["nothing", *c["rest"]], first
        for _ in range(c["rounds"]):
            control = _trust(more, cfg, n_obs, learned, heralds=False)
            tools = _make_levels(more, cfg, n_obs)
            whole = Rest(whole, Levels(tools, n_obs, "mixture", control, names=more, **sees))
        return whole
    structure, n = kind.replace("mix", "mixture"), len(levels)
    costs = [level.cost for level in levels]
    control = _learned_control(structure, use, cfg, n_obs) if learned else None
    if structure == "greedy":
        settings = {k: c[k] for k in ("check", "margin", "memory", "lam", "importance")}
        control = GreedyControl(n, n_obs, costs, **settings, gate=control)
    elif control is None:
        control = RecordControl(n, n_obs, structure, c["taus"], c["temp"], c["lam"], costs)
    return Levels(levels, n_obs, structure, control, names=use, sees_state=c["sees_state"])


def build(name: str, cfg: dict, n_obs: int, obs: np.ndarray | None = None):
    """Build a model. `obs` is only used to replay a recorded slow unit, when `cache_slow` is on."""
    if name.removesuffix("_learned") in ("mix", "stack", "greedy", "combined"):
        levels, gate = _build_levels(name, cfg, n_obs), cfg["levels"]["fast"]
        return levels if gate is None else FastSlow(levels, cfg, n_obs, "credit", gate)
    kinds = {"M0": None, "M1": ("fixed", "reliability"), "M2": ("credit", "reliability")}
    kinds["M3"] = ("credit", "learned")
    if name not in kinds:
        raise ValueError(f"unknown model {name!r}")
    slow = _slow(cfg, n_obs)
    if cfg["cache_slow"] and obs is not None:
        slow = _recorded(slow, {k: cfg[k] for k in ("slow", "precision")}, obs)
    return slow if name == "M0" else FastSlow(slow, cfg, n_obs, *kinds[name])
