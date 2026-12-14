"""Channels for the new units in the main world: cues with delayed effects, and a level that jumps.

cue_i, effect_i   effect i flashes a log-normal delay after cue i, with mean `means[i]`; a share
                  `omit` of effects never comes                    -> hazard unit, pairer, decay bank
decoy_j           flashes at random, at the rate of a cue          -> nothing: noise for the pairer
jumps             a level that jumps by N(0, jump) at random, with chance 1 / jump_every per step,
                  under noise of sd jump_noise                     -> change detector

The rules are those of the probe worlds (probes.py), so the units meet here what they won there.
The oracle of a flash channel is the chance that it flashes on the next step; that of `jumps` is the
current level. All off by default; a random stream of their own leaves the rest of the world as it was.
"""

from __future__ import annotations

import numpy as np

from basic_units.world.extra import MEAN, PERSISTENCE, Channel

EVENT_NAMES = ("cue", "effect", "decoy", "jumps")


def event_names(cfg: dict | None) -> list[str]:
    """The channels, in order, that `event_channels` makes for this config."""
    if not cfg:
        return []
    pairs = [f"{kind}_{i}" for i in range(len(cfg["means"])) for kind in ("cue", "effect")]
    return [*pairs, *(f"decoy_{j}" for j in range(cfg["decoys"])), "jumps"]


def event_channels(cfg: dict | None, steps: int, rng: np.random.Generator) -> dict[str, Channel]:
    """means       mean delay of every cue-effect pair, in steps (geometric mean)
    spread      sd of the log delay
    omit        share of effects that never come
    decoys      channels that flash at random
    jump_every  mean steps between jumps of the level; jump: sd of a jump; jump_noise: sd of noise
    """
    if not cfg:
        return {}
    from basic_units.world import probes  # probes builds on the generator, which imports this

    pairs, level = rng.spawn(2)
    world = probes.delays(
        steps,
        list(cfg["means"]),
        int(pairs.integers(2**31)),
        spread=cfg["spread"],
        omit=cfg["omit"],
        distractors=cfg["decoys"],
    )
    names = event_names(cfg)
    out = {
        name: Channel(world.obs[:, c].astype(float), world.chance[:, c], np.full(steps, MEAN))
        for c, name in enumerate(names[:-1])
    }
    jumps = probes.change(
        steps, int(level.integers(2**31)), 1 / cfg["jump_every"], cfg["jump"], cfg["jump_noise"]
    )
    out["jumps"] = Channel(jumps.obs[:, 0], jumps.level, np.full(steps, PERSISTENCE))
    return out
