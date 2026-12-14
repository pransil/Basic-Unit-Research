"""Several predictors of rising complexity, combined as a mixture or as a residual stack."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from basic_units import eval as ev
from basic_units import models
from basic_units.levels import (
    GreedyControl,
    LearnedControl,
    Levels,
    RecordControl,
    RunningAverage,
)
from basic_units.run import online
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything

CONFIGS = Path(__file__).parents[1] / "configs"
BASE = load_config(CONFIGS / "base.yaml")


class Fixed:
    """Always predicts the same, and keeps the targets it was given."""

    cost = 1.0

    def __init__(self, value):
        self.value, self.targets = np.asarray(value, float), []

    def step(self, obs, target=None):
        self.targets.append(None if target is None else np.array(target))
        return self.value


def record(n_levels, n_obs, structure, temp=1.0, lam=0.0, costs=None, taus=(1, 10, 100)):
    costs = [0.0] * n_levels if costs is None else costs
    return RecordControl(n_levels, n_obs, structure, list(taus), temp, lam, costs)


def combine(levels, n_obs, structure, **settings):
    return Levels(levels, n_obs, structure, record(len(levels), n_obs, structure, **settings))


def config(model, *overrides):
    small = ["slow.hidden=8", "levels.small_hidden=4", "levels.order=2", "world.steps=300"]
    return load_config(CONFIGS / "base.yaml", [f"model={model}", *small, *overrides])


# ---------------------------------------------------------------- what each level learns from


def test_every_level_of_a_mixture_learns_the_observation_itself():
    levels = [Fixed([1.0]), Fixed([2.0])]
    both = combine(levels, 1, "mixture")
    for value in (5.0, 7.0):
        both.step(np.array([value]))
    assert [level.targets[1][0] for level in levels] == [7.0, 7.0]


def test_every_level_of_a_stack_learns_what_the_levels_below_got_wrong():
    levels = [Fixed([1.0]), Fixed([2.0]), Fixed([4.0])]
    stack = combine(levels, 1, "stack")
    stack.step(np.array([5.0]))
    gates = stack.weights[:, 0].copy()
    stack.step(np.array([7.0]))
    below = [0.0, gates[0] * 1, gates[0] * 1 + gates[1] * 2]
    assert np.allclose([level.targets[1][0] for level in levels], [7 - b for b in below])


def test_the_first_step_has_no_target():
    level = Fixed([1.0])
    combine([level], 1, "mixture").step(np.array([3.0]))
    assert level.targets == [None]


# ---------------------------------------------------------------- how they are put together


def test_a_mixture_is_a_weighted_average_and_a_stack_a_gated_sum():
    parts = [[1.0, 0.0], [3.0, 5.0]]
    for structure in ("mixture", "stack"):
        both = combine([Fixed(p) for p in parts], 2, structure)
        out = both.step(np.zeros(2))
        assert np.allclose(out, (both.weights * np.array(parts)).sum(0))
        assert (both.weights >= 0).all() and (both.weights <= 1).all()
        if structure == "mixture":
            assert np.allclose(both.weights.sum(0), 1)


def test_a_two_level_stack_with_one_trace_is_the_phase_1_gate():
    from basic_units.units.gate import ReliabilityGate

    rng = np.random.default_rng(0)
    control, old = record(2, 3, "stack", taus=(100,)), ReliabilityGate(3, 0.01, True)
    for _ in range(50):
        obs, parts = rng.normal(size=3), rng.normal(size=(2, 3))
        base = np.zeros(3)  # what level 1 corrects
        control.update(np.stack([obs, obs]), np.stack([obs - base - p for p in parts]), None)
        old.update(obs, obs - parts[1])
    assert np.allclose(control.value(None)[1], old.value(), atol=1e-6)


def test_the_better_level_wins_channel_by_channel():
    levels = [Fixed([0.0, 1.0]), Fixed([1.0, 0.0])]  # the truth is zero everywhere
    mixture = combine(levels, 2, "mixture", temp=0.1)
    for _ in range(20):
        mixture.step(np.zeros(2))
    assert mixture.weights[0, 0] > 0.99 and mixture.weights[1, 1] > 0.99


def test_a_stack_shuts_out_a_level_that_only_hurts_and_keeps_one_that_helps():
    stack = combine([Fixed([1.0]), Fixed([2.0]), Fixed([-5.0])], 1, "stack", temp=0.1)
    for _ in range(50):
        stack.step(np.array([3.0]))
    assert np.allclose(stack.weights[:, 0], [1, 1, 0], atol=0.01)


@pytest.mark.parametrize("structure", ["mixture", "stack"])
def test_a_higher_price_never_gives_more_weight_to_the_costly_level(structure):
    weight = []
    for lam in (0.0, 0.5, 5.0):
        both = combine([Fixed([1.0]), Fixed([0.5])], 1, structure, lam=lam, costs=[0.0, 1.0])
        for _ in range(20):
            both.step(np.array([1.2]))
        weight.append(both.weights[1, 0])
    assert weight[0] > weight[1] > weight[2]


def test_long_traces_remember_a_level_that_is_rarely_needed():
    """Level 1 was far better for a while, then both are equal for 200 steps."""
    kept = []
    for taus in ((1, 10), (1, 10, 100, 1000)):
        control = record(2, 1, "mixture", taus=taus)
        for t in range(400):
            bad = 1.0 if t < 200 else 0.01
            control.update(None, np.array([[bad], [0.01]]), None)
        kept.append(control.value(None)[1, 0])
    assert kept[0] == pytest.approx(0.5, abs=0.02) and kept[1] > 0.6


# ---------------------------------------------------------------- one tool at a time


def greedy(levels, n_obs=1, **settings):
    settings = {"check": 10, "margin": 0.05, "memory": 100, "lam": 0.0} | settings
    costs = [level.cost for level in levels]
    return Levels(levels, n_obs, "greedy", GreedyControl(len(levels), n_obs, costs, **settings))


def order(model, channel=0):
    """The tools in use on a channel, first applied first."""
    place = model.control.place[:, channel]
    return [int(k) for k in np.argsort(place) if place[k] >= 0]


def test_greedy_takes_the_tool_that_helps_most_then_the_one_that_helps_most_with_the_rest():
    model = greedy([Fixed([1.0]), Fixed([-5.0]), Fixed([2.0])])
    sizes = []
    for _ in range(60):
        out = model.step(np.array([3.0]))
        sizes.append(len(order(model)))
    assert order(model) == [2, 0] and out[0] == 3
    assert sizes[5] == 0 and sizes[15] == 1 and sizes[25] == 2  # one at every check


def test_greedy_stops_when_the_rest_is_not_worth_it():
    model = greedy([Fixed([2.0]), Fixed([0.02])])
    for _ in range(60):
        model.step(np.array([3.0]))
    assert order(model) == [0]


def test_a_tool_in_use_learns_what_was_left_for_it_and_a_waiting_tool_what_is_left_now():
    levels = [Fixed([1.0]), Fixed([-5.0]), Fixed([2.0])]
    model = greedy(levels)
    for _ in range(60):
        model.step(np.array([3.0]))
    assert [level.targets[-1][0] for level in levels] == [1, 0, 3]


def test_greedy_chooses_for_every_channel_by_itself():
    model = greedy([Fixed([1.0, 0.0]), Fixed([0.0, 1.0])], n_obs=2)
    for _ in range(60):
        model.step(np.ones(2))
    assert (order(model, 0), order(model, 1)) == ([0], [1])


def test_greedy_drops_a_tool_that_has_come_to_hurt():
    model = greedy([Fixed([2.0])])
    for _ in range(60):
        model.step(np.array([2.0]))
    assert order(model) == [0]
    for _ in range(60):
        model.step(np.array([0.0]))
    assert order(model) == []


def test_greedy_drops_a_costly_tool_that_no_longer_earns_its_price():
    """It still helps a little, so only its price can take it out."""
    model = greedy([Fixed([2.0])], lam=2.0)
    for _ in range(60):
        model.step(np.array([2.0]))
    assert order(model) == [0]
    for _ in range(400):
        model.step(np.array([10.0]))
    assert order(model) == []


def test_greedy_doubts_a_tool_until_its_record_is_clear():
    """The tool is right half the time, so it is a coin toss. Then it is always right."""
    model = greedy([Fixed([1.0])], margin=10.0)
    for t in range(400):
        model.step(np.array([t % 2.0]))
    assert model.doubt()[0] == pytest.approx(0.25, abs=0.01)
    for _ in range(2000):
        model.step(np.array([1.0]))
    assert model.doubt()[0] < 0.01


def test_more_is_tried_where_it_matters_more():
    """Both channels need the same two tools. The second tool saves little, so at this price only
    the important channel gets it."""
    tools = []
    for importance in ([1.0, 1.0], [1.0, 20.0]):
        levels = [Fixed([2.0, 2.0]), Fixed([0.5, 0.5])]
        levels[0].cost = 0.0
        model = greedy(levels, n_obs=2, lam=2.0, importance=importance)
        for _ in range(100):
            model.step(np.array([3.0, 3.0]))
        tools.append([len(order(model, c)) for c in range(2)])
    assert tools == [[1, 1], [1, 2]]


# ---------------------------------------------------------------- learned control


@pytest.mark.parametrize("structure, start", [("mixture", 1 / 3), ("stack", 1 / 2)])
def test_learned_control_starts_without_a_favourite(structure, start):
    seed_everything(0)
    control = LearnedControl(3, 2, 4, structure, hidden=8, lr=0.02)
    assert np.allclose(control.value(np.array([1.0, -2.0, 0.5, 3.0])), start)


@pytest.mark.parametrize("structure", ["mixture", "stack"])
def test_learned_control_can_use_the_context(structure):
    """Level 0 is right when the feature is +1 and level 1 when it is -1: no fixed weight works."""
    seed_everything(0)
    control = LearnedControl(2, 1, 1, structure, hidden=8, lr=0.02)
    rng, error = np.random.default_rng(0), []
    for _ in range(1500):
        sign = rng.choice([-1.0, 1.0])
        w = control.value(np.array([sign]))
        parts = np.array([[1.0 if sign > 0 else 0.0], [0.0 if sign > 0 else 1.0]])
        error.append(((w * parts).sum() - 1.0) ** 2)
        control.learn(parts, np.array([1.0]), np.ones(1))
    assert np.mean(error[-200:]) < 0.01


# ---------------------------------------------------------------- doubt


@pytest.mark.parametrize("structure", ["mixture", "stack"])
def test_doubt_is_the_spread_of_what_the_levels_might_mean(structure):
    """The variance of the prediction if the weights were chances: of picking a level in a mixture,
    and of including each correction in a stack."""
    rng = np.random.default_rng(1)
    parts = rng.normal(size=(3, 2))
    both = combine([Fixed(p) for p in parts], 2, structure)
    out = both.step(np.zeros(2))
    w = both.weights
    if structure == "mixture":
        draws = np.array([[rng.choice(3, p=w[:, c]) for c in range(2)] for _ in range(20000)])
        sampled = np.take_along_axis(parts, draws, axis=0)
    else:
        sampled = ((rng.random((20000, 3, 2)) < w) * parts).sum(1)
    assert np.allclose(sampled.mean(0), out, atol=0.03)
    assert np.allclose(sampled.var(0), both.doubt(), rtol=0.06)


def test_there_is_no_doubt_when_the_levels_agree():
    mixture = combine([Fixed([2.0]), Fixed([2.0])], 1, "mixture")
    mixture.step(np.zeros(1))
    assert mixture.doubt()[0] == 0


# ---------------------------------------------------------------- taking a level away


@pytest.mark.parametrize("structure", ["mixture", "stack"])
def test_a_level_that_is_switched_off_is_neither_run_nor_heard(structure):
    levels = [Fixed([1.0]), Fixed([2.0]), Fixed([3.0])]
    both = combine(levels, 1, structure)
    both.step(np.zeros(1))
    both.switch_off(1)
    both.step(np.zeros(1))
    out = both.step(np.zeros(1))
    assert len(levels[1].targets) == 1 and both.weights[1, 0] == 0
    assert out[0] == pytest.approx(both.weights[0, 0] * 1 + both.weights[2, 0] * 3)
    if structure == "mixture":
        assert both.weights.sum() == pytest.approx(1)


# ---------------------------------------------------------------- the levels themselves


def test_the_running_average_settles_on_the_mean():
    level, rng = RunningAverage(1, rate=0.01), np.random.default_rng(0)
    out = [level.step(x, x)[0] for x in rng.normal(3.0, 1.0, size=(2000, 1))]
    assert out[0] == pytest.approx(3.0, abs=3) and np.mean(out[-500:]) == pytest.approx(3, abs=0.1)


def test_linear_ar_can_learn_another_target_than_its_input():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(400, 2))
    model = ev.LinearAR(2, order=1, ridge=1.0)
    for before, now in zip([None, *obs[:-1]], obs, strict=True):
        out = model.step(now, None if before is None else 3 * before)
    assert np.allclose(out, 3 * obs[-1], atol=0.1)


def test_the_slow_unit_can_learn_another_target_than_its_input():
    cfg = config("M0", "slow.lr=0.01")
    seed_everything(0)
    slow = models.build("M0", cfg, 1)
    for t in range(1500):
        out = slow.step(np.array([float(t % 2)], np.float32), np.array([5.0], np.float32))
    assert out[0] == pytest.approx(5.0, abs=0.3)


def test_the_slow_unit_learns_its_input_unless_told_otherwise():
    cfg, obs = config("M0"), np.random.default_rng(0).normal(size=(60, 3)).astype(np.float32)
    runs = []
    for given in (False, True):
        seed_everything(0)
        slow = models.build("M0", cfg, 3)
        runs.append([slow.step(o, o) if given else slow.step(o) for o in obs])
    assert np.array_equal(*runs)


# ---------------------------------------------------------------- whole models


@pytest.mark.parametrize(
    "model", ["mix", "mix_learned", "stack", "stack_learned", "greedy", "greedy_learned"]
)
def test_models_run_and_report_their_weights(model):
    from basic_units.world.generator import generate

    cfg = config(model)
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    built = models.build(model, cfg, stream.obs.shape[1])
    out = online(built, stream.obs)
    assert out.shape == stream.obs.shape and np.isfinite(out).all()
    stats = built.stats()
    for name in cfg["levels"]["use"]:
        assert 0 <= stats[f"weight/{name}"] <= 1


@pytest.mark.parametrize("model", ["mix", "stack"])
def test_with_only_the_full_slow_unit_a_mixture_is_m0(model):
    from basic_units.world.generator import generate

    cfg = config(model, "levels.use=[full]")
    obs = generate(cfg["world"], 0).obs
    seed_everything(0)
    alone = online(models.build("M0", cfg, obs.shape[1]), obs)
    seed_everything(0)
    built = models.build(model, cfg, obs.shape[1])
    mine = online(built, obs)
    if model == "mix":
        assert np.allclose(mine, alone)
    else:  # a stack still decides how far to trust its only level
        assert mine.shape == alone.shape and (built.weights <= 1).all()


def test_both_structures_start_from_the_same_levels():
    cfg = config("mix")
    built = []
    for model in ("mix", "stack", "mix_learned", "stack_learned"):
        seed_everything(3)
        built.append(models.build(model, cfg, 27).levels[-1].cell.W.detach().numpy())
    assert all(np.array_equal(built[0], other) for other in built[1:])


def test_the_full_slow_unit_starts_the_same_whatever_the_other_levels():
    weights = []
    for use in ("[full]", "[small,full]", "[persistence,mean,linear,small,full]"):
        seed_everything(3)
        built = models.build("stack", config("stack", f"levels.use={use}"), 27)
        weights.append(built.levels[-1].cell.W.detach().numpy())
    assert np.array_equal(weights[0], weights[1]) and np.array_equal(weights[0], weights[2])


def test_costs_rise_with_the_level():
    built = models.build("mix", copy.deepcopy(BASE) | {"model": "mix"}, 27)
    costs = [level.cost for level in built.levels]
    assert costs[0] < costs[1] < costs[3] < costs[4]


def test_unknown_level_or_structure_is_refused():
    with pytest.raises(ValueError, match="level"):
        models.build("mix", config("mix", "levels.use=[persistence,nope]"), 27)
    with pytest.raises(ValueError, match="structure"):
        Levels([Fixed([1.0])], 1, "pile", record(1, 1, "mixture"))


@pytest.mark.parametrize("model", ["mix_learned", "stack_learned"])
@pytest.mark.parametrize("gate", ["reliability", "learned"])
def test_a_fast_unit_can_correct_the_levels_without_changing_them(model, gate):
    from basic_units.world.generator import generate

    cfg = config(model)
    obs = generate(cfg["world"], 0).obs
    seed_everything(0)
    alone = online(models.build(model, cfg, obs.shape[1]), obs)
    seed_everything(0)
    both = models.build(model, config(model, f"levels.fast={gate}"), obs.shape[1])
    inner = []
    for o in obs:
        both.step(o)
        inner.append(both.slow_prediction)
    assert np.allclose(inner, alone)
    assert both.writes > 0 and "weight/full" in both.stats()


# ---------------------------------------------------------------- tools that cover some channels


class Partial(Fixed):
    """A tool that says something about some channels only."""

    def __init__(self, value, covers):
        super().__init__(value)
        self.covers = np.asarray(covers, bool)


def test_learned_control_gives_no_weight_where_a_level_says_nothing():
    seed_everything(0)
    control = LearnedControl(2, 2, 3, "mixture", hidden=8, lr=0.02)
    control.cover = np.array([[True, True], [True, False]])
    w = control.value(np.zeros(3))
    assert np.allclose(w, [[0.5, 1.0], [0.5, 0.0]])


def test_what_a_level_does_not_cover_is_not_counted_as_its_error():
    from basic_units.trust import TrustControl

    levels = [Fixed([1.0, 1.0]), Partial([0.0, 0.0], [True, False])]
    trust = TrustControl(2, 2, memory=500, hold=50, tails=[2, 100])
    both = Levels(levels, 2, "mixture", trust)
    assert np.array_equal(trust.cover, [[True, True], [True, False]])
    for _ in range(3):
        both.step(np.array([1.0, 7.0]))
    assert both._errors[1, 1] == 0 and both._errors[0, 1] != 0
    assert both.weights[1, 1] == 0
