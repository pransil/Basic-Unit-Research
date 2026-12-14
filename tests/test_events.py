"""Channels for the new units in the main world: cues with delayed effects, and a level that jumps."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from basic_units.utils.config import load_config
from basic_units.world.events import EVENT_NAMES
from basic_units.world.extra import MEAN, PERSISTENCE
from basic_units.world.generator import generate, layout

CONFIGS = Path(__file__).parents[1] / "configs"
WORLD = load_config(CONFIGS / "base.yaml")["world"]
EVENTS = {"means": [30, 300], "spread": 0.3, "omit": 0.3, "decoys": 2, "jump_every": 500}
EVENTS |= {"jump": 1.0, "jump_noise": 0.5}


def world(steps=20000, **events):
    cfg = copy.deepcopy(WORLD)
    cfg["steps"] = steps
    cfg["extra"]["events"] = EVENTS | events
    return cfg


def col(stream, name):
    return stream.obs[:, stream.groups[name].start]


def test_events_are_off_by_default_and_leave_everything_else_as_it_was():
    plain = generate(copy.deepcopy(WORLD) | {"steps": 3000}, 3)
    more = generate(world(3000), 3)
    n = plain.obs.shape[1]
    assert more.obs.shape[1] == n + 2 * 2 + 2 + 1
    assert np.array_equal(plain.obs, more.obs[:, :n])
    assert np.array_equal(plain.oracle, more.oracle[:, :n])


def test_the_channels_are_named_and_in_order():
    stream = generate(world(3000), 0)
    names = [n for n in stream.groups if n in EVENT_NAMES or n.split("_")[0] in EVENT_NAMES]
    assert names == ["cue_0", "effect_0", "cue_1", "effect_1", "decoy_0", "decoy_1", "jumps"]


def test_an_effect_follows_its_cue_after_about_the_mean_delay_and_some_never_come():
    stream = generate(world(60000), 0)
    for i, mean in enumerate(EVENTS["means"]):
        cues = np.flatnonzero(col(stream, f"cue_{i}"))
        effects = np.flatnonzero(col(stream, f"effect_{i}"))
        delays = [effects[effects > c][0] - c for c in cues[:-1] if (effects > c).any()]
        assert np.median(delays) == pytest.approx(mean, rel=0.3)
        assert len(effects) / len(cues) == pytest.approx(1 - EVENTS["omit"], abs=0.12)


def test_flash_channels_are_zero_or_one_and_their_oracle_is_a_chance():
    stream = generate(world(5000), 1)
    for name in ("cue_0", "effect_0", "cue_1", "effect_1", "decoy_0", "decoy_1"):
        c = stream.groups[name].start
        assert set(np.unique(stream.obs[:, c])) <= {0.0, 1.0}
        assert (stream.oracle[:, c] >= 0).all() and (stream.oracle[:, c] <= 1).all()
        assert (stream.needed[name] == MEAN).all()


def test_the_oracle_of_the_jumping_level_is_the_level_and_the_rest_is_noise():
    stream = generate(world(60000), 2)
    c = stream.groups["jumps"].start
    left = stream.obs[1:, c] - stream.oracle[:-1, c]
    assert left.std() == pytest.approx(0.5, rel=0.1)  # noise, plus a jump now and then
    assert (stream.needed["jumps"] == PERSISTENCE).all()
    jumps = np.abs(np.diff(stream.oracle[:, c])) > 0
    assert jumps.mean() == pytest.approx(1 / 500, rel=0.35)


def test_events_and_shifting_channels_can_be_on_together():
    cfg = world(2000)
    cfg["extra"]["shift"] = {"hold": 300, "shares": [0.05, 0.95], "lag": 40, "lag_spread": 0.1}
    stream = generate(cfg, 0)
    assert stream.groups == layout(cfg)
    assert stream.obs.shape[1] == stream.groups["jumps"].stop


@pytest.mark.parametrize("name", ["base", "levels", "shift", "combined"])
def test_the_layout_can_be_known_without_making_the_stream(name):
    cfg = load_config(CONFIGS / f"{name}.yaml", ["world.steps=500"])["world"]
    assert layout(cfg) == generate(cfg, 0).groups
