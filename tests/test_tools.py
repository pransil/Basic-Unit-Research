"""The new units as tools of the router: each covers some channels and says nothing about the rest."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from basic_units import models
from basic_units.run import online
from basic_units.tools import PerChannel, UnitTool, make_unit_tool, pick
from basic_units.units.change import ChangeDetector
from basic_units.units.lookup import LookupTable
from basic_units.units.predict import Prediction
from basic_units.units.symbols import Symbolizer
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.world.generator import generate, layout

CONFIGS = Path(__file__).parents[1] / "configs"
NEW = ["lookup", "counts", "bank", "change", "pairer"]


class Echo:
    """A unit that predicts what it saw, with variance 2."""

    def step(self, obs):
        obs = np.asarray(obs, float)
        return Prediction(obs.copy(), np.full(len(obs), 2.0))


def test_a_tool_fills_only_the_channels_it_covers():
    tool = UnitTool(Echo(), n_obs=5, feed=[1, 3], out=[1, 3])
    out = tool.step(np.arange(5.0))
    assert out.shape == (5,)
    assert np.array_equal(out, [0, 1, 0, 3, 0])
    assert np.array_equal(tool.covers, [False, True, False, True, False])
    assert np.array_equal(tool.var[[1, 3]], [2, 2]) and np.isinf(tool.var[[0, 2, 4]]).all()


def test_a_tool_may_cover_fewer_channels_than_its_unit_predicts():
    tool = UnitTool(Echo(), n_obs=4, feed=[0, 1, 2], out=[0, 1, 2], keep=[2])
    out = tool.step(np.array([5.0, 6.0, 7.0, 8.0]))
    assert np.array_equal(out, [0, 0, 7, 0]) and tool.covers.sum() == 1


def test_a_tool_learns_from_what_it_sees_whatever_target_it_is_given():
    table = LookupTable(1, Symbolizer(slice(0, 1), None), history=1)
    a = UnitTool(table, n_obs=1, feed=[0], out=[0])
    b = UnitTool(LookupTable(1, Symbolizer(slice(0, 1), None), history=1), 1, [0], [0])
    xs = np.random.default_rng(0).normal(size=(50, 1))
    for x in xs:
        assert np.array_equal(a.step(x, target=x + 100), b.step(x))


def test_per_channel_units_are_independent():
    """A jump on one channel does not make the other's detector think its level changed."""
    both = PerChannel(lambda: ChangeDetector(1, hazard=0.01, max_run=100), 2)
    alone = ChangeDetector(1, hazard=0.01, max_run=100)
    rng = np.random.default_rng(0)
    for t in range(300):
        x = rng.normal(0, 0.1, 2) + (5.0 if t > 150 else 0.0) * np.array([1.0, 0.0])
        got = both.step(x)
        want = alone.step(x[1:])
    assert got.mean.shape == (2,)
    assert got.mean[1] == pytest.approx(want.mean[0]) and got.var[1] == pytest.approx(want.var[0])


def test_groups_are_picked_by_name_or_pattern_and_missing_ones_are_skipped():
    groups = {"retina": slice(0, 3), "signal_now": slice(3, 4), "signal_later": slice(4, 5)}
    assert pick(["retina"], groups) == [0, 1, 2]
    assert pick(["signal_*", "cue_*"], groups) == [3, 4]
    assert pick(["*"], groups) == [0, 1, 2, 3, 4]


@pytest.fixture(scope="module")
def events_cfg():
    return load_config(CONFIGS / "units_events.yaml", ["world.steps=400"])


@pytest.mark.parametrize("name", NEW)
def test_every_new_unit_can_be_made_for_the_world_and_covers_its_groups(name, events_cfg):
    groups = layout(events_cfg["world"])
    n_obs = max(s.stop for s in groups.values())
    tool = make_unit_tool(name, events_cfg, groups, n_obs)
    want = {
        "lookup": ["retina"],
        "counts": ["lamps"],
        "change": ["steady", "drift", "regime", "jumps"],
        "pairer": ["signal_now", "signal_later", "cue_0", "effect_0", "cue_1", "effect_1"]
        + ["decoy_0", "decoy_1"],
    }.get(name)
    covered = set(np.flatnonzero(tool.covers))
    if want is None:  # the bank predicts every channel
        assert covered == set(range(n_obs))
    else:
        assert covered == {c for g in want for c in range(groups[g].start, groups[g].stop)}
    stream = generate(events_cfg["world"], 0)
    out = np.array([tool.step(o) for o in stream.obs[:100]])
    assert np.isfinite(out).all() and (out[:, ~tool.covers] == 0).all()


def test_the_full_system_runs_and_gives_no_weight_where_a_tool_says_nothing(events_cfg):
    cfg = copy.deepcopy(events_cfg)
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    predicted = online(model, stream.obs)
    assert np.isfinite(predicted).all()
    first = model.slow.first  # the fast unit holds the rounds; the first round has the new units
    names, w = first.names, first.weights
    assert np.allclose(w.sum(0), 1)
    for k, level in enumerate(first.levels):
        if hasattr(level, "covers"):
            assert (w[k, ~level.covers] == 0).all(), names[k]
            assert (first.control.ahead[k, ~level.covers] == 0).all(), names[k]


def test_the_full_system_is_the_same_twice_for_one_seed(events_cfg):
    cfg = copy.deepcopy(events_cfg)
    cfg["world"]["steps"] = 150
    stream = generate(cfg["world"], 1)
    runs = []
    for _ in range(2):
        seed_everything(1)
        runs.append(online(models.build(cfg["model"], cfg, stream.obs.shape[1]), stream.obs))
    assert np.array_equal(*runs)


def test_a_unit_that_is_not_known_is_refused(events_cfg):
    groups = layout(events_cfg["world"])
    with pytest.raises(ValueError, match="unknown"):
        make_unit_tool("crystal_ball", events_cfg, groups, 10)


# ---------------------------------------------------------------- learning (slow)


def _cheap_router(use: list[str], seed: int, steps: int = 20000):
    """The trust router without gate, fast unit, signals or second round, on the world of
    units_events.yaml with only the ball, lamps, noise and the event channels."""
    cfg = load_config(
        CONFIGS / "units_events.yaml",
        ["model=combined", "levels.rest=null", "levels.fast=null", f"world.steps={steps}"],
    )
    cfg["levels"]["use"] = use
    for key in ("shift", "steady", "drift", "echo", "regime"):
        cfg["world"]["extra"][key] = None
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    weights = []
    predicted = np.empty_like(stream.obs)
    for t, obs in enumerate(stream.obs):
        predicted[t] = model.step(obs)
        if t >= steps // 2:
            weights.append(model.weights.copy())
    return stream, predicted, np.mean(weights, 0), model.names


def _excess(stream, predicted, group):
    c, half = stream.groups[group], len(stream.obs) // 2
    y = stream.obs[half + 1 :, c]
    mine = ((predicted[half:-1, c] - y) ** 2).mean()
    return (mine - ((stream.oracle[half:-1, c] - y) ** 2).mean()) / y.var()


@pytest.mark.slow
def test_the_router_hands_a_jumping_level_to_the_change_detector_and_the_ball_to_the_lookup():
    """Seed 0 (a tuning seed): change detector 0.59 of the weight on `jumps`, excess 0.0069 -> 0.0028;
    see experiments/2026-12-14-units-in-router.md for the full designs on unseen seeds."""
    plain = _cheap_router(["persistence", "mean", "linear"], 0)
    more = _cheap_router(["persistence", "mean", "linear", "lookup", "change"], 0)
    weight = dict(zip(more[3], more[2][:, more[0].groups["jumps"].start], strict=True))
    assert weight["change"] > 0.4
    assert _excess(*more[:2], "jumps") < 0.7 * _excess(*plain[:2], "jumps")
    assert _excess(*more[:2], "retina") < 0.5 * _excess(*plain[:2], "retina")


@pytest.mark.slow
def test_on_a_flash_channel_the_trust_router_prefers_persistence_to_the_pairer():
    """A weak spot, kept as a test so that a fix shows: the pairer alone is at the oracle on the
    effect channels, but the trust goes to persistence, which is exactly right on every quiet step."""
    stream, predicted, weights, names = _cheap_router(
        ["persistence", "mean", "linear", "bank", "pairer"], 0
    )
    c = stream.groups["effect_0"].start
    weight = dict(zip(names, weights[:, c], strict=True))
    assert weight["persistence"] > 0.8 and weight["pairer"] < 0.1


def test_a_unit_for_channels_the_world_lacks_covers_nothing_and_says_zero():
    tool = UnitTool(Echo(), n_obs=3, feed=[], out=[])
    assert not tool.covers.any() and np.array_equal(tool.step(np.ones(3)), np.zeros(3))
