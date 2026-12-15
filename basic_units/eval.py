"""Metrics for next-step prediction, and the baselines every model is compared with (SPEC §7).

A model is anything with `step(obs) -> prediction of the next obs`. It learns inside `step`, when
the observation that its last prediction was about arrives. Row t of a prediction array is about
step t + 1, so a stream of T steps has T - 1 scored rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from basic_units.world.extra import NAMES
from basic_units.world.generator import Stream
from basic_units.world.motifs import BLINK, IDLE, KICK, MOTIF_NAMES, ONE_OFF, PULSE
from basic_units.world.shift import SHIFTING

EXTRA = (*NAMES, *SHIFTING)  # the signals are left out: nothing about them can be predicted

# the error columns on which each motif shows
CHANNELS = {BLINK: ["lamp0"], KICK: ["retina"], PULSE: ["lamp1"], ONE_OFF: ["lamp0", "lamp1"]}
LAMPS = ["lamp0", "lamp1", "lamp2"]


def errors(
    predicted: np.ndarray, stream: Stream, start: int = 0, stop: int | None = None
) -> dict[str, np.ndarray]:
    """Squared error per scored row in [start, stop): the mean over the retina, over the noise
    channels, and for each lamp and extra channel by itself."""
    stop = len(stream.obs) - 1 if stop is None else stop
    square = (predicted[start:stop] - stream.obs[start + 1 : stop + 1]) ** 2
    lamps, noise = square[:, stream.groups["lamps"]], square[:, stream.groups["noise"]]
    return {
        "retina": square[:, stream.groups["retina"]].mean(1),
        **{f"lamp{i}": lamps[:, i] for i in range(lamps.shape[1])},
        "noise": noise.mean(1) if noise.shape[1] else np.full(len(square), np.nan),
        **{k: square[:, stream.groups[k]].mean(1) for k in EXTRA if k in stream.groups},
    }


def group_means(e: dict[str, np.ndarray]) -> dict[str, float]:
    """MSE per channel group."""
    return {
        "retina": float(e["retina"].mean()),
        "lamps": float(np.mean([e[k].mean() for k in LAMPS])),
        "noise": float(e["noise"].mean()),
        **{k: float(e[k].mean()) for k in EXTRA if k in e},
    }


def layers(stream: Stream) -> dict[str, np.ndarray]:
    """Which rows predict a step between motifs, a motif's first step (nobody can know it), or a
    step whose motif has already opened (so history and cue decide it, up to the step after it)."""
    now, following = stream.motif[:-1] != IDLE, stream.motif[1:] != IDLE
    return {"between": ~now & ~following, "onset": ~now & following, "inside": now}


# ---------------------------------------------------------------- occurrences of motifs


@dataclass(frozen=True)
class Occurrence:
    motif: str
    variant: int
    start: int
    length: int
    nth: int  # 1 for the first time this situation is seen, 2 for the second, ...

    @property
    def rows(self) -> slice:
        """The rows about its predictable steps: the second step up to the one after the motif."""
        return slice(self.start, self.start + self.length)


def occurrences(stream: Stream) -> list[Occurrence]:
    """Every complete motif in the stream. `nth` counts repeats of the same situation: the same
    motif and variant and, for a kick, the same direction, because the two sides of the track share
    no retina cells."""
    seen: dict[tuple, int] = {}
    out = []
    for start in np.flatnonzero(stream.step == 0):
        motif, variant = int(stream.motif[start]), int(stream.variant[start])
        after = np.flatnonzero(stream.motif[start:] == IDLE)
        if len(after) == 0:
            break  # cut off by the end of the stream
        key = (motif, variant, int(stream.direction[start]) if motif == KICK else 0)
        seen[key] = seen.get(key, 0) + 1
        out.append(Occurrence(MOTIF_NAMES[motif], variant, int(start), int(after[0]), seen[key]))
    return out


def occurrence_error(o: Occurrence, e: dict[str, np.ndarray]) -> float:
    """Mean error over the predictable rows, on the channels the motif drives."""
    return float(np.mean([e[k][o.rows].mean() for k in CHANNELS[MOTIF_NAMES.index(o.motif)]]))


def split_error(o: Occurrence, e: dict[str, np.ndarray], split: dict[int, int]) -> float:
    """Error on the one step where the variants part, which only the cue predicts."""
    motif = MOTIF_NAMES.index(o.motif)
    return float(np.mean([e[k][o.start + split[motif] - 1] for k in CHANNELS[motif]]))


def summary(predicted: np.ndarray, stream: Stream) -> dict[str, float]:
    """Scores for a whole stream, each over all of it and (`late/...`) over its second half.

    mse, ratio     per channel group; ratio is to the oracle's error
    skill          per channel group; 1 = the oracle, 0 = persistence
    excess         per channel group, and their mean: error above the oracle's, in units of the
                   channels' variance. 0 = the oracle. Unlike skill, it holds up where persistence
                   is already close to perfect
    motif, split   per motif: 1 = every predictable step right, 0 = as if the motif were ignored.
                   `split` looks only at the step where the variants part
    nth            the same score on the 1st, 2nd and 5th time a situation is seen
    """
    e, oracle, persistence, layer0 = (
        errors(p, stream) for p in (predicted, stream.oracle, stream.obs, stream.layer0)
    )
    found, half = occurrences(stream), len(stream.obs) // 2
    out: dict[str, float] = {}
    for prefix, first in (("", 0), ("late/", half)):
        mine, best, naive = (
            group_means({k: v[first:] for k, v in x.items()}) for x in (e, oracle, persistence)
        )
        excess = {}
        for group in mine:
            out[f"{prefix}mse/{group}"] = mine[group]
            out[f"{prefix}ratio/{group}"] = mine[group] / best[group] if best[group] else np.nan
            spread = np.mean(stream.obs[first + 1 :, stream.groups[group]].var(0))
            excess[group] = (mine[group] - best[group]) / spread if spread else np.nan
            out[f"{prefix}excess/{group}"] = excess[group]
        out[f"{prefix}excess/mean"] = np.mean(list(excess.values()))
        for group in (g for g in mine if g != "noise"):
            gap = naive[group] - best[group]
            out[f"{prefix}skill/{group}"] = (naive[group] - mine[group]) / gap if gap else np.nan
        for name in MOTIF_NAMES:
            group = [o for o in found if o.motif == name and o.start >= first]
            if not group:
                continue
            out[f"{prefix}motif/{name}"] = _score(group, e, layer0)
            if name != "one_off":
                out[f"{prefix}split/{name}"] = _score(group, e, layer0, stream.split)
    for name in ("blink", "kick", "pulse"):
        for nth in (1, 2, 5):
            group = [o for o in found if o.motif == name and o.nth == nth]
            if group:
                out[f"nth/{name}/{nth}"] = _score(group, e, layer0)
    return {k: float(v) for k, v in out.items()}


def _score(group: list[Occurrence], e: dict, layer0: dict, split: dict | None = None) -> float:
    """1 - error / the error of ignoring the motif; NaN if ignoring it costs nothing."""
    mine, ignoring = (
        np.mean(
            [occurrence_error(o, x) if split is None else split_error(o, x, split) for o in group]
        )
        for x in (e, layer0)
    )
    return 1 - mine / ignoring if ignoring else np.nan


# ---------------------------------------------------------------- lives of memories


def memory_kinds(lives: list[tuple[int, int | None]], stream: Stream) -> list[str]:
    """What each memory is about. One written at step t holds what followed step t - 1: a motif's
    first step ("onset", which nothing predicts), a later step of a motif or its end (that motif's
    name), or neither ("nothing")."""
    out = []
    for born, _ in lives:
        if stream.motif[born - 1] != IDLE:
            out.append(MOTIF_NAMES[stream.motif[born - 1]])
        else:
            out.append("onset" if stream.motif[born] != IDLE else "nothing")
    return out


def memory_summary(lives: list[tuple[int, int | None]], stream: Stream) -> dict[str, float]:
    """Per kind: how many were written, their mean life in steps (a survivor's life counts up to the
    end of the stream), and how many are still there."""
    end, out = len(stream.obs), {}
    kinds = memory_kinds(lives, stream)
    for kind in (*MOTIF_NAMES, "onset", "nothing"):
        mine = [life for life, k in zip(lives, kinds, strict=True) if k == kind]
        if mine:
            out[f"memory/{kind}/written"] = len(mine)
            out[f"memory/{kind}/mean_life"] = float(
                np.mean([(end if lost is None else lost) - born for born, lost in mine])
            )
            out[f"memory/{kind}/alive"] = sum(lost is None for _, lost in mine)
    return out


# ---------------------------------------------------------------- baselines


class Persistence:
    """Predicts that nothing changes."""

    cost = 0

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        return obs


class Replay:
    """Plays back predictions made elsewhere, so the oracle can run like any other model."""

    def __init__(self, predictions: np.ndarray):
        self._rows = iter(predictions)

    def step(self, obs: np.ndarray) -> np.ndarray:
        return next(self._rows)


class LinearAR:
    """Ridge regression from the last `order` observations, refitted at every step on all of the
    past (recursive least squares gives the same weights as solving it from scratch).

    With `forget` below 1, the past counts less the older it is: a step k steps back weighs
    forget**k, so the fit follows a rule that changes (memory about 1 / (1 - forget) steps). The
    inverse is kept from growing without bound in directions that no input excites."""

    MAX_TRACE = 1e8  # cap on the trace of the inverse, per feature

    def __init__(self, n_obs: int, order: int, ridge: float, forget: float = 1.0):
        if not 0 < forget <= 1:
            raise ValueError(f"forget must be in (0, 1], not {forget}")
        n = n_obs * order + 1
        self.forget = forget
        self._past = np.zeros((order, n_obs))  # newest first
        self._p = np.eye(n) / ridge  # inverse of (features' features + ridge)
        self._w = np.zeros((n, n_obs))
        self._x: np.ndarray | None = None
        self.cost = 2 * n * n + 2 * n * n_obs  # multiply-adds per step, to learn and to predict

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        """Learns to predict `target`, or else the observation itself."""
        target = obs if target is None else target
        if self._x is not None:  # learn from the target that has just arrived
            px, lam = self._p @ self._x, self.forget
            gain = px / (lam + self._x @ px)
            self._w += np.outer(gain, target - self._x @ self._w)
            self._p -= np.outer(gain, px)
            if lam < 1:
                self._p /= lam
                cap = self.MAX_TRACE * len(self._p)
                if (trace := np.trace(self._p)) > cap:
                    self._p *= cap / trace
        self._past = np.roll(self._past, 1, axis=0)
        self._past[0] = obs
        self._x = np.append(self._past.ravel(), 1.0)
        return self._x @ self._w
