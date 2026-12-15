"""Units placed on channels by utility, tried rarely, instead of by hand (selection.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from basic_units import models
from basic_units.levels import Levels
from basic_units.run import online
from basic_units.selection import (
    GroupTool,
    Selector,
    Utility,
    channel_kinds,
    group_kind,
)
from basic_units.trust import TrustControl
from basic_units.units.predict import Prediction
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.world.generator import generate

CONFIGS = Path(__file__).parents[1] / "configs"


# ---------------------------------------------------------------- kinds of channel


def test_channels_are_sorted_into_kinds_by_their_own_statistics():
    rng = np.random.default_rng(0)
    n = 3000
    flash = (rng.random(n) < 0.03).astype(float)
    level = np.repeat(rng.normal(size=n // 100), 100) + 0.0
    smooth = rng.normal(size=n)
    held = np.repeat(rng.integers(0, 2, n // 500), 500).astype(float)  # 0/1 but held long
    kinds = channel_kinds(np.stack([flash, level, smooth, held], 1))
    assert kinds == ["flash", "level", "continuous", "level"]


def test_a_group_takes_the_kind_of_most_of_its_channels_and_is_an_array_from_four_on():
    assert group_kind(["flash"]) == "flash"
    assert group_kind(["continuous"] * 16) == "continuous array"
    assert group_kind(["level", "flash", "flash"]) == "flash"


# ---------------------------------------------------------------- a tool with places


class Constant:
    """Predicts `value` on every channel it is given; counts its steps."""

    cost = 1

    def __init__(self, channels, value):
        self.n, self.value, self.steps = len(channels), value, 0

    def step(self, x):
        self.steps += 1
        return Prediction(np.full(self.n, self.value), np.ones(self.n))


def tool(**kw):
    groups = {"a": [0, 1], "b": [2]}
    made = {}

    def make(group, variant):
        made[(group, variant)] = Constant(groups[group], 7.0 if variant == "x" else 3.0)
        return made[(group, variant)]

    t = GroupTool(
        "const", n_obs=4, groups=groups, variants={"a": ["x", "y"], "b": ["x"]}, make=make
    )
    return t, made


def test_a_group_tool_runs_only_what_is_placed_or_on_trial_and_covers_only_what_is_placed():
    t, made = tool()
    assert np.array_equal(t.step(np.zeros(4)), np.zeros(4)) and not made and not t.covers.any()
    t.place("a", "x")
    t.start_trial([("b", "x"), ("a", "y")])
    out = t.step(np.zeros(4))
    assert np.array_equal(t.covers, [True, True, False, False])
    assert np.array_equal(out, [7, 7, 0, 0])  # what is on trial runs apart, unheard
    assert np.array_equal(t.trial_parts[("a", "y")], [3, 3])
    assert np.array_equal(t.trial_parts[("b", "x")], [7])
    t.end_trial()
    t.step(np.zeros(4))
    assert (
        made[("a", "y")].steps == 1 and made[("b", "x")].steps == 1 and made[("a", "x")].steps == 2
    )


def test_a_tool_holds_one_variant_per_group():
    t, _ = tool()
    t.place("a", "x")
    t.place("a", "y")
    assert t.placed == {"a": "y"}
    t.drop("a")
    assert t.placed == {} and not t.covers.any()


# ---------------------------------------------------------------- utility


def test_the_gain_of_a_candidate_is_what_it_adds_beyond_rescaling_the_prediction():
    """y = truth, the router's prediction is truth + noise of the same size. Rescaled, it leaves
    half of the variance; with the truth itself as candidate nothing is left; with a noisy or a
    constant candidate, nothing is gained."""
    rng = np.random.default_rng(0)
    truth = rng.normal(size=4000)
    mix = truth + rng.normal(size=4000)
    for candidate, want in (
        (truth, 0.5),
        (mix, 0.0),
        (rng.normal(size=4000) * 3, 0.0),
        (np.zeros(4000), 0.0),
    ):
        u = Utility()
        for y, m, p in zip(truth, mix, candidate, strict=True):
            u.add(y, m, p)
        assert u.gain() == pytest.approx(want, abs=0.02)


def test_two_noisy_views_of_the_truth_add_up():
    """Each view alone, rescaled, leaves 1/2 of the variance; the two together leave 1/3."""
    rng = np.random.default_rng(1)
    u = Utility()
    for _ in range(4000):
        y = rng.normal()
        u.add(y, y + rng.normal(), y + rng.normal())
    assert u.gain() == pytest.approx(1 / 2 - 1 / 3, abs=0.03)


def test_the_loss_from_taking_a_placed_tool_away_is_in_units_of_the_channel_variance():
    u, ys = Utility(), np.linspace(-1, 1, 101)
    for y in ys:
        u.add_removal(y, mix=y, mix_without=y + 0.5)
    assert u.loss() == pytest.approx(0.25 / ys.var())


def test_a_blend_fitted_to_noise_gains_nothing_on_the_steps_it_was_not_fitted_to():
    """The blend weight is fitted on alternate blocks and scored on the others, so a candidate of
    pure noise cannot buy a gain by chance."""
    rng = np.random.default_rng(2)
    gains = []
    for _ in range(20):
        u = Utility()
        for y, p in rng.normal(size=(2000, 2)):
            u.add(y, 0.0, p)
        gains.append(u.gain())
    assert np.mean(gains) < 0


# ---------------------------------------------------------------- the router takes tools in and out


def test_trust_can_take_a_tool_in_and_out_of_a_channel_while_it_runs():
    c = TrustControl(2, 2, memory=500, hold=50, tails=[2, 100], cover=np.array([[1, 1], [0, 1]]))
    c.value(None)
    c.admit(1, [0])
    w = c.value(None)
    assert w[1, 0] > 0 and np.allclose(w.sum(0), 1)
    c.retire(1, [0, 1])
    w = c.value(None)
    assert (w[1] == 0).all() and np.allclose(w.sum(0), 1)


# ---------------------------------------------------------------- the selector


class Perfect:
    """Knows the pattern 1, 0, 0, 1, ... on its channel: a 1 follows two 0s."""

    cost = 1

    def __init__(self):
        self.last = [1.0, 1.0]

    def step(self, x):
        self.last = [self.last[1], float(x[0])]
        return Prediction(np.array([float(self.last == [0.0, 0.0])]), np.ones(1))


class Mean:
    cost = 1

    def step(self, obs, target=None):
        return np.array([1 / 3, 0.0])  # the mean of each channel


def pattern(n, rng):
    x = np.zeros((n, 2))
    x[:, 0] = (np.arange(n) % 3 == 0).astype(float)
    x[:, 1] = rng.normal(size=n)
    return x


def selected(start=None, steps=3000):
    rng = np.random.default_rng(0)
    groups = {"pattern": [0], "noise": [1]}
    perfect = GroupTool("perfect", 2, groups, {g: ["only"] for g in groups}, lambda g, v: Perfect())
    trust = TrustControl(2, 2, memory=500, hold=50, tails=[2, 100])
    levels = Levels([Mean(), perfect], 2, "mixture", trust, names=["mean", "perfect"])
    selector = Selector(
        levels, groups, warmup=200, every=10**9, window=1000, min_gain=0.01, start=start
    )
    levels.selector = selector
    xs = pattern(steps, rng)
    for x in xs:
        levels.step(x)
    return perfect, selector, levels


def test_a_tool_is_placed_where_it_earns_its_price_and_nowhere_else():
    perfect, selector, levels = selected()
    assert perfect.placed == {"pattern": "only"}
    gains = selector.history[-1]["gains"]
    assert (
        gains[("perfect", "pattern", "only")] > 0.5 and gains[("perfect", "noise", "only")] < 0.01
    )
    assert levels.weights[1, 0] > 0.9 and levels.weights[1, 1] == 0


def test_nothing_is_placed_before_the_first_trial_ends():
    perfect, _, _ = selected(steps=1100)
    assert perfect.placed == {}


def test_what_was_inherited_is_placed_at_once_by_the_kind_of_its_channel():
    perfect, selector, _ = selected(start={"flash": ["perfect/only"]}, steps=250)
    assert selector.kinds["pattern"] == "flash"
    assert perfect.placed == {"pattern": "only"}


def test_a_sensor_inherits_by_its_own_name_before_its_kind():
    perfect, selector, _ = selected(start={"noise": ["perfect/only"], "flash": []}, steps=250)
    assert perfect.placed == {"noise": "only"}  # its own line; "flash" (pattern's kind) has none


def test_a_placed_tool_that_no_longer_earns_its_price_is_dropped():
    perfect, selector, _ = selected(start={"continuous": ["perfect/only"]}, steps=1300)
    assert "noise" not in perfect.placed
    assert any(d["what"] == "drop" for d in selector.history[-1]["decisions"])


# ---------------------------------------------------------------- rare events

EVERY = 50  # the rare channel flashes once every EVERY steps


class Knower:
    """Knows when the rare channel flashes next: EVERY steps after the last flash."""

    cost = 1

    def __init__(self):
        self.since = None

    def step(self, x):
        self.since = 0 if x[0] > 0.5 else (None if self.since is None else self.since + 1)
        return Prediction(np.array([float(self.since == EVERY - 1)]), np.ones(1))


class RareMean:
    cost = 1

    def step(self, obs, target=None):
        return np.array([1 / EVERY, 0.0])


def rare(events=0, longest=None, steps=4000):
    rng = np.random.default_rng(0)
    groups = {"rare": [0], "noise": [1]}
    knower = GroupTool("knower", 2, groups, {g: ["only"] for g in groups}, lambda g, v: Knower())
    trust = TrustControl(2, 2, memory=500, hold=50, tails=[2, 100])
    levels = Levels([RareMean(), knower], 2, "mixture", trust, names=["mean", "knower"])
    selector = Selector(
        levels, groups, warmup=200, every=10**9, window=1000, min_gain=0.01,
        events=events, longest=longest,
    )  # fmt: skip
    levels.selector = selector
    x = np.zeros((steps, 2))
    x[:, 0] = (np.arange(steps) % EVERY == 0).astype(float)
    x[:, 1] = rng.normal(size=steps)
    seen = []
    for obs in x:
        levels.step(obs)
        seen.append((selector.t, dict(knower.placed)))
    return knower, selector, seen


def decided(selector, group):
    return [h["step"] for h in selector.history if any(group == g for _, g, _ in h["gains"])]


def test_without_an_event_count_every_group_is_decided_when_the_window_ends():
    _, selector, _ = rare()
    assert decided(selector, "rare") == [1200] and decided(selector, "noise") == [1200]


def test_a_flash_group_with_too_few_events_keeps_its_trial_until_it_has_seen_enough():
    knower, selector, seen = rare(events=30, longest=3000)
    assert decided(selector, "noise") == [1200]  # the window's end, as before
    (when,) = decided(selector, "rare")
    # 10 flashes in the scored half of the window (500 steps); 30 take 1,000 more scored steps
    assert 1200 < when <= 200 + 500 + 30 * EVERY + 1
    assert knower.placed == {"rare": "only"}
    assert all("rare" not in placed for t, placed in seen if t < when)


def test_a_trial_kept_open_for_events_ends_at_the_longest_it_may_last():
    _, selector, _ = rare(events=10**6, longest=2500)
    assert decided(selector, "rare") == [200 + 2500]


def test_a_kept_trial_must_end_before_the_next_begins():
    with pytest.raises(ValueError):
        rare(events=30, longest=10**9 + 1)


# ---------------------------------------------------------------- the full system


def small(*more):
    return load_config(
        CONFIGS / "select.yaml",
        [
            "world.steps=700",
            "levels.select.warmup=100",
            "levels.select.window=200",
            "levels.select.every=300",
            *more,
        ],
    )


@pytest.mark.slow  # whole model with a selector: tens of seconds on CPU
def test_the_full_system_selects_its_units_and_runs():
    cfg = small()
    cfg["world"]["extra"]["events"] = {
        "means": [30, 300], "spread": 0.3, "omit": 0.3, "decoys": 2,
        "jump_every": 500, "jump": 1.0, "jump_noise": 0.5,
    }  # fmt: skip
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    predicted = online(model, stream.obs)
    assert np.isfinite(predicted).all()
    first = model.slow.first
    assert len(first.selector.history) == 2  # trials ended at steps 300 and 600
    assert np.allclose(first.weights.sum(0), 1)
    for k, level in enumerate(first.levels):
        if hasattr(level, "covers"):
            assert (first.weights[k, ~level.covers] == 0).all()


@pytest.mark.slow  # whole model with a selector: tens of seconds on CPU
def test_the_full_system_is_the_same_twice_for_one_seed():
    cfg = small("world.steps=400")
    stream = generate(cfg["world"], 1)
    runs = []
    for _ in range(2):
        seed_everything(1)
        runs.append(online(models.build(cfg["model"], cfg, stream.obs.shape[1]), stream.obs))
    assert np.array_equal(*runs)


def test_of_two_candidates_that_know_the_same_only_one_joins():
    from basic_units.selection import Joint

    rng = np.random.default_rng(3)
    j = Joint(1, 3)
    for _ in range(4000):
        y = rng.normal()
        same = y + 0.1 * rng.normal()
        j.add(y, y + rng.normal(), [same, same, rng.normal()])
    chosen = [c for c, _ in j.forward(0.001)]
    assert len(chosen) == 1 and chosen[0] in (0, 1)


def test_of_two_candidates_that_know_the_same_the_cheaper_joins():
    from basic_units.selection import Joint

    rng = np.random.default_rng(4)
    j = Joint(1, 2)
    for _ in range(4000):
        y = rng.normal()
        same = y + 0.1 * rng.normal()
        j.add(y, y + rng.normal(), [same, same])
    assert [c for c, _ in j.forward(0.001, prices=[0.01, 0.0])] == [1]
    assert j.forward(0.001, prices=[0.6, 0.6]) == []  # worth less than it costs


@pytest.mark.slow  # whole model with a selector: tens of seconds on CPU
def test_a_generation_is_born_with_what_the_record_says_its_kinds_inherit(tmp_path):
    for kind in ("flash", "level", "continuous"):
        for name in (kind, f"{kind} array"):
            (tmp_path / "kinds").mkdir(exist_ok=True)
            entry = {"name": name, "inherit": ["change/only"], "generations": []}
            (tmp_path / "kinds" / f"{name.replace(' ', '_')}.yaml").write_text(
                yaml.safe_dump(entry)
            )
    cfg = small("world.steps=150", f"levels.select.start={tmp_path}")
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    online(model, stream.obs)
    placed = model.slow.first.selector.placements()["change"]
    assert placed and set(placed.values()) == {"only"}  # every group, from the warm-up on
    assert set(placed) == set(model.slow.first.selector.kinds)
