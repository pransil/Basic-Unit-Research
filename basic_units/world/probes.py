"""Small probe worlds, one per kind of regularity, each built so that one new unit should win it.

ball     the main world's ball alone, no motifs, no context lamp           -> lookup table
delays   cues, and effects that follow them after a log-normal delay;
         some effects never come; distractor channels flash at the same rate -> decay bank, hazard,
                                                                              pairer
change   a level that jumps at random times, under noise                   -> change detector
motifs   lamps that play fixed short sequences at random times             -> counting model

Each probe gives the per-step oracle: the best prediction of the next step for someone who knows
the rules but not the random draws to come.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from basic_units.utils.config import load_config
from basic_units.world.generator import Stream, generate

BASE = Path(__file__).parents[2] / "configs" / "base.yaml"


def ball(steps: int, seed: int) -> Stream:
    cfg = copy.deepcopy(load_config(BASE)["world"])
    cfg["steps"], cfg["context_hold"] = steps, None
    for name in ("blink", "kick", "pulse"):
        cfg["motifs"][name]["mean_gap"] = None
    cfg["motifs"]["one_off"]["window"] = None
    return generate(cfg, seed)


# --- delays -------------------------------------------------------------------------------------


def delay_pmf(mean: float, spread: float, upto: int) -> np.ndarray:
    """P(delay = k) for k = 0..upto, when delay = max(rint(exp(N(log mean, spread))), 1)."""
    edges = np.log(np.maximum(np.arange(upto + 2) - 0.5, 1e-12))
    cdf = 0.5 * np.vectorize(math.erfc)(-(edges - math.log(mean)) / (spread * math.sqrt(2)))
    pmf = np.diff(cdf)
    pmf[1] += cdf[0] + pmf[0]  # every delay under 1.5 rounds to 1
    pmf[0] = 0.0
    return pmf


@dataclass(frozen=True)
class DelayWorld:
    """Channel 2i is the cue of pair i, 2i + 1 its effect; distractors follow the pairs.
    `chance[t, c]` is the oracle's chance that channel c flashes at t + 1."""

    obs: np.ndarray
    chance: np.ndarray
    pairs: list[tuple[int, int]]
    means: list[float]


def delays(
    steps: int,
    means: list[float],
    seed: int,
    spread: float = 0.3,
    omit: float = 0.0,
    distractors: int = 0,
) -> DelayWorld:
    """One cue-effect pair per mean delay. A cue comes between mean/2 and 2 x mean steps after the
    last effect (or after the time the effect would have come, when it is omitted)."""
    rng = np.random.default_rng(seed)
    n = 2 * len(means) + distractors
    obs, chance = np.zeros((steps, n), np.float32), np.zeros((steps, n))
    for i, mean in enumerate(means):
        cue, effect = 2 * i, 2 * i + 1
        upto = int(mean * math.exp(6 * spread)) + 2
        pmf = delay_pmf(mean, spread, upto)
        survive = 1 - np.cumsum(pmf)  # P(delay > k)
        t = 0
        while True:
            t += 2 + int(rng.integers(int(mean // 2), int(2 * mean) + 1))
            delay = max(int(np.rint(math.exp(rng.normal(math.log(mean), spread)))), 1)
            if t + delay >= steps:
                break
            obs[t, cue] = 1
            came = rng.random() >= omit
            if came:
                obs[t + delay, effect] = 1
            end = min(t + delay if came else t + upto, steps - 1)
            for w in range(0, end - t):  # at step t + w, the chance of a flash at t + w + 1
                alive = (1 - omit) * survive[w]
                chance[t + w, effect] = (1 - omit) * pmf[w + 1] / (alive + omit) if w < upto else 0
            t += delay
        gap = 2 + 1.25 * mean + mean  # mean steps from cue to cue
        chance[:, cue] = 1 / gap  # not exact: the cue's timing is part known; close enough
    for d in range(distractors):
        c = 2 * len(means) + d
        rate = 1 / (2 + 2.25 * means[d % len(means)])
        obs[:, c] = rng.random(steps) < rate
        chance[:, c] = rate
    return DelayWorld(obs, chance, [(2 * i, 2 * i + 1) for i in range(len(means))], list(means))


# --- change ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChangeWorld:
    obs: np.ndarray  # (steps, 1)
    level: np.ndarray  # the true level at each step
    changes: np.ndarray  # steps at which a new level starts


def change(
    steps: int, seed: int, hazard: float = 1 / 500, jump: float = 1.0, noise: float = 0.5
) -> ChangeWorld:
    rng = np.random.default_rng(seed)
    new = rng.random(steps) < hazard
    new[0] = True
    levels = np.cumsum(np.where(new, rng.normal(0, jump, steps), 0.0))
    obs = levels + rng.normal(0, noise, steps)
    return ChangeWorld(obs[:, None].astype(np.float64), levels, np.flatnonzero(new[1:]) + 1)


# --- motifs ------------------------------------------------------------------------------------

DEFAULT_MOTIFS = (
    ((1, 0, 0), (0, 0, 0), (1, 0, 0)),  # blink
    ((0, 0.25, 0), (0, 0.5, 0), (0, 0.75, 0), (0, 1, 0)),  # ramp
    ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 0), (0, 0, 1)),  # longer
)


@dataclass(frozen=True)
class MotifWorld:
    obs: np.ndarray
    oracle: np.ndarray  # row t predicts obs[t + 1]
    motif: np.ndarray  # -1 when idle
    step: np.ndarray  # position in the motif, -1 when idle
    occurrence: np.ndarray  # how many times this motif had started before, -1 when idle


def motifs(
    steps: int,
    seed: int,
    patterns: tuple = DEFAULT_MOTIFS,
    gaps: tuple[float, ...] = (40, 150, 600),
    noise: float = 0.0,
) -> MotifWorld:
    """While idle, motif m starts on the next step with chance 1/gaps[m] (at most one at a time).
    Lamps show 0 when idle."""
    rng = np.random.default_rng(seed)
    pats = [np.array(p, float) for p in patterns]
    n = pats[0].shape[1]
    rates = np.array([1 / g for g in gaps])
    idle_next = rates @ np.stack([p[0] for p in pats])  # expected first row, from idle
    obs, oracle = np.zeros((steps, n)), np.zeros((steps, n))
    motif, step, occ = (np.full(steps, -1) for _ in range(3))
    counts = np.zeros(len(pats), int)
    m, k = -1, -1
    for t in range(steps):
        if m >= 0 and k + 1 < len(pats[m]):
            k += 1
        else:
            m, k = -1, -1
            draw = rng.random()
            hit = np.flatnonzero(draw < np.cumsum(rates))
            if t > 0 and len(hit):
                m, k = int(hit[0]), 0
                counts[m] += 1
        if m >= 0:
            obs[t], motif[t], step[t], occ[t] = pats[m][k], m, k, counts[m] - 1
        # what comes at t + 1
        oracle[t] = pats[m][k + 1] if m >= 0 and k + 1 < len(pats[m]) else idle_next
    obs += rng.normal(0, noise, obs.shape)
    return MotifWorld(obs, oracle, motif, step, occ)
