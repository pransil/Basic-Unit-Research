"""Trust in tools that can move within a few steps, and a tool that learns where it is trusted."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from basic_units import models
from basic_units.levels import Levels
from basic_units.run import online
from basic_units.trust import (
    DISAGREE,
    FALLING,
    RANDOM,
    Kinds,
    Nothing,
    OwnHistory,
    Rest,
    TrustControl,
)
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.world.generator import generate

CONFIGS = Path(__file__).parents[1] / "configs"


def control(n_tools=2, n_obs=1, **settings):
    return TrustControl(
        n_tools, n_obs, **({"memory": 500, "hold": 200, "tails": [2, 100]} | settings)
    )


def feed(c, errors):
    """Shows the control the errors of every tool, step by step. Returns its weights after each."""
    out = []
    for e in errors:
        e = np.asarray(e, float).reshape(c.trust.shape)
        c.observe(None, None, None, e, np.ones(e.shape[1]))
        out.append(c.value(None))
    return np.array(out)


def phases(rng, lengths, small=0.2, large=1.0):
    """Tool 0 errs little in the first phase, tool 1 in the second, and so on."""
    for i, n in enumerate(lengths):
        sizes = (small, large) if i % 2 == 0 else (large, small)
        yield from rng.normal(size=(n, 2)) * sizes


# ---------------------------------------------------------------- trust


def test_trust_always_adds_up_to_one():
    w = feed(control(3, 4), np.random.default_rng(0).normal(size=(200, 3, 4)))
    assert np.allclose(w.sum(1), 1) and (w >= 0).all()


def test_trust_follows_a_change_within_a_few_steps():
    w = feed(control(), phases(np.random.default_rng(0), [300] * 10))
    right = np.array([w[300 * i + 8 : 300 * i + 299, i % 2, 0].mean() for i in range(4, 10)])
    assert right.min() > 0.95


def test_one_bad_error_does_not_undo_a_good_record():
    c = control()
    feed(c, phases(np.random.default_rng(0), [300] * 4 + [100]))
    feed(c, [[1.0, 0.2]])
    after = feed(c, [[0.1, 1.0]] * 3)
    assert after[-1, 0, 0] > 0.9


def test_a_tool_that_was_away_is_remembered_as_it_was():
    """How much a tool errs when it is right does not fade while it waits."""
    c = control()
    feed(c, phases(np.random.default_rng(0), [300, 300]))
    before = c.usual[0, 0]
    feed(c, np.random.default_rng(1).normal(size=(3000, 2)) * (1.0, 0.2))
    assert c.usual[0, 0] == pytest.approx(before, rel=0.2)


def test_it_learns_how_often_things_change():
    rare = control(hold=200)
    feed(rare, phases(np.random.default_rng(0), [1000] * 6))
    often = control(hold=200)
    feed(often, phases(np.random.default_rng(0), [40] * 150))
    assert often.leaves()[:, 0].mean() > 5 * rare.leaves()[:, 0].mean()


def test_it_starts_without_a_favourite_and_hedges_while_the_evidence_is_thin():
    c = control(3)
    assert np.allclose(c.value(None), 1 / 3)
    w = feed(c, [[0.5, 0.6, 0.55]] * 3)
    assert w[-1].max() < 0.6


def test_a_tool_that_is_switched_off_gets_no_weight():
    c = control(3)
    feed(c, np.random.default_rng(0).normal(size=(50, 3, 1)))
    c.on[1] = False
    w = feed(c, np.random.default_rng(1).normal(size=(5, 3, 1)))
    assert (w[:, 1] == 0).all() and np.allclose(w.sum(1), 1)


def test_it_learns_how_much_an_outlier_says():
    """Tool 0 is off by a lot once in 20 steps, also when it is right. Where errors are normal, one
    that large is proof that the tool is wrong; here it is not."""
    rng = np.random.default_rng(0)
    plain = rng.normal(size=(3000, 2)) * (0.1, 1.0)
    spiky = plain.copy()
    spiky[::20, 0] = 1.0
    drop = []
    for errors in (plain, spiky):
        c = control()
        feed(c, errors)
        before = c.value(None)[0, 0]
        drop.append(before - feed(c, [[1.0, 0.5]])[-1, 0, 0])
    assert drop[0] > 0.9 and drop[1] < 0.3


def test_the_usual_error_is_right_for_normal_errors_whatever_the_tail():
    for tails in ([2], [100]):
        c = control(1, tails=tails)
        feed(c, np.random.default_rng(0).normal(size=(4000, 1)) * 0.3)
        spread = {2: 0.75, 100: 1.0}[
            tails[0]
        ]  # the t with 2 degrees that fits a normal is narrower
        assert np.sqrt(c.usual[0, 0]) == pytest.approx(0.3 * spread, rel=0.1)


# ---------------------------------------------------------------- learning where it is trusted


def repeating(n, rng, period=5):
    pattern = rng.normal(size=period)
    return np.sqrt(0.95) * (pattern - pattern.mean())[np.arange(n) % period] / pattern.std()


def test_own_history_learns_a_repeating_sequence_for_every_channel_by_itself():
    rng = np.random.default_rng(0)
    x = np.stack([repeating(400, rng), repeating(400, rng, 3)], axis=1)
    tool = OwnHistory(2, order=8, ridge=0.01)
    out = np.array([tool.step(o) for o in x])
    assert np.abs(out[200:-1] - x[201:]).max() < 0.05


def test_own_history_ignores_steps_on_which_it_is_not_trusted():
    tool = OwnHistory(1, order=3, ridge=0.01)
    for x in np.random.default_rng(0).normal(size=(50, 1)):
        tool.focus = np.zeros(1)
        assert tool.step(x)[0] == 0


def test_a_tool_that_learns_where_it_is_trusted_does_not_settle_for_a_compromise():
    """Half sequence, half chance, in turns. Learning from all of it halves the weights."""
    rng = np.random.default_rng(0)
    x = np.where(np.arange(4000) // 200 % 2 == 0, repeating(4000, rng), rng.normal(size=4000))
    left = {}
    for trusted_only in (False, True):
        tool, out = OwnHistory(1, order=8, ridge=0.01), []
        for t, value in enumerate(x):
            if trusted_only:
                tool.focus = np.array([float(t // 200 % 2 == 0)])
            out.append(tool.step(np.array([value]))[0])
        rows = [t for t in range(2000, 3999) if t // 200 % 2 == 0 and t % 200 > 10]
        left[trusted_only] = np.mean((np.array(out)[rows] - x[np.array(rows) + 1]) ** 2)
    assert left[True] < 0.25 * left[False]


class SoSo:
    """Always a bit off, so it is the safe choice whenever something unusual goes on."""

    cost = 1.0

    def __init__(self, rng):
        self._rng = rng

    def step(self, obs, target=None):
        return 0.3 + 0.3 * self._rng.normal(size=1)


def test_a_tool_that_seeks_surprises_learns_what_the_others_leave_undone():
    """Mostly nothing happens. Now and then 1, 0, 1 comes along, and the last 1 can be known. The
    so-so tool takes the steps that go wrong, so a tool that learns only where it is trusted never
    gets to learn them. (When to listen to it is for the gate to find out.)"""
    rng = np.random.default_rng(0)
    x = np.zeros(6000)
    starts = np.cumsum(rng.integers(20, 60, 140))
    starts = starts[starts < 5990]
    x[starts], x[starts + 2] = 1, 1
    last = starts[starts > 3000] + 2
    says = {}
    for seeks in (False, True):
        tools = [OwnHistory(1, 4, 0.01), SoSo(np.random.default_rng(1))]
        model = trusting([*tools, OwnHistory(1, 4, 0.01, seeks=seeks)])
        parts = np.array([model.step(np.array([v])) * 0 + model.parts[2] for v in x])
        says[seeks] = parts[last - 1].mean()
    assert says[False] < 0.2 and says[True] > 0.9


def test_levels_tell_a_tool_how_much_it_was_trusted():
    class Listens:
        cost = 1.0

        def __init__(self):
            self.focus = None

        def step(self, obs, target=None):
            return np.zeros(1)

    class Fixed:
        cost = 1.0

        def step(self, obs, target=None):
            return np.ones(1)

    tool, c = Listens(), control()
    levels = Levels([tool, Fixed()], 1, "mixture", c)
    for _ in range(30):
        levels.step(np.ones(1))
    assert tool.focus == pytest.approx(c.trust[0]) and tool.focus[0] < 0.1


# ---------------------------------------------------------------- working on what is left


class Copies:
    """Knows one of two parts of the signal, and adds nothing to the other."""

    cost = 1.0

    def __init__(self, part):
        self._part, self.targets = iter(part), []

    def step(self, obs, target=None):
        self.targets.append(target)
        return np.array([next(self._part)])


def two_parts(n=600):
    rng = np.random.default_rng(0)
    big, small = rng.normal(size=n + 1) * 2, rng.normal(size=n + 1)
    return big, small, (big + small)[:-1, None]


def trusting(tools, n_obs=1):
    return Levels(tools, n_obs, "mixture", control(len(tools), n_obs))


def test_the_rest_is_taken_on_by_the_next_layer():
    """The signal is the sum of two parts, and each tool knows one. No choice of one tool will do."""
    big, small, obs = two_parts()
    alone = trusting([Copies(big[1:]), Copies(small[1:])])
    layered = Rest(trusting([Copies(big[1:])]), trusting([Nothing(), Copies(small[1:])]))
    left = [np.mean((online(m, obs)[300:-1] - obs[301:]) ** 2) for m in (alone, layered)]
    assert left[0] > 0.5 and left[1] < 0.01


def test_the_next_layer_learns_what_the_first_got_wrong():
    big, small, obs = two_parts(5)
    tool = Copies(small[1:])
    online(Rest(trusting([Copies(big[1:])]), trusting([Nothing(), tool])), obs)
    assert np.allclose(np.ravel(tool.targets[1:]), small[1:5])


def test_the_next_layer_stays_silent_when_nothing_can_be_done_about_the_rest():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(3000, 1))
    guess = Copies(rng.normal(size=3000))
    layered = Rest(trusting([Nothing()]), trusting([Nothing(), guess]))
    assert np.abs(online(layered, obs)[1000:]).mean() < 0.05


# ---------------------------------------------------------------- kinds of error


def test_doubt_comes_from_the_trust_that_was_earned_and_not_from_the_learned_gate():
    """A gate is trained to make the error small, so its weights are not chances."""

    class Sure:
        def value(self, features, prior):
            return np.array([[1.0], [0.0]])

        def learn(self, *_):
            pass

    levels = Levels([Copies(np.ones(50)), Copies(-np.ones(50))], 1, "mixture", control())
    levels.control.gate = Sure()
    for _ in range(20):
        out = levels.step(np.zeros(1))  # both are equally wrong
    assert out[0] == 1 and levels.doubt()[0] == pytest.approx(1, abs=0.01)


def test_doubt_counts_every_round():
    sides = [Copies(np.ones(50)), Copies(-np.ones(50))]
    layered = Rest(trusting([Nothing()]), trusting(sides))
    for _ in range(20):
        layered.step(np.zeros(1))
    assert layered.doubt()[0] == pytest.approx(1, abs=0.01)


def kinds(error, doubt):
    k = Kinds(1)
    for e, d in zip(error, doubt, strict=True):
        k.update(np.array([e]), np.array([d]))
    return k.verdict()[0]


def test_the_three_kinds_of_error():
    chance = np.random.default_rng(0).normal(size=20000) ** 2
    none, steps = np.zeros(20000), np.arange(20000)
    assert kinds(chance, none) == RANDOM
    assert kinds(chance, none + 0.5) == DISAGREE
    assert kinds(chance * np.exp(-steps / 8000), none) == FALLING


def test_chance_alone_is_hardly_ever_taken_for_progress():
    rng, wrong = np.random.default_rng(0), 0
    k = Kinds(200)
    for t in range(12000):
        k.update(rng.normal(size=200) ** 2, np.zeros(200))
        if t % 1000 == 999 and t > 3000:
            wrong += (k.verdict() == FALLING).mean() / 9
    assert wrong < 0.02


def test_turns_of_good_and_bad_phases_are_not_taken_for_progress():
    rng, wrong = np.random.default_rng(0), []
    phase = np.cumsum(rng.random((20000, 100)) < 1 / 300, axis=0) % 2
    k = Kinds(100)
    for t in range(20000):
        k.update(rng.normal(size=100) ** 2 * np.where(phase[t], 1.0, 0.05), np.zeros(100))
        if t % 1000 == 999 and t > 4000:
            wrong.append((k.verdict() == FALLING).mean())
    assert np.mean(wrong) < 0.03


# ---------------------------------------------------------------- the model


def small(model, *overrides):
    sizes = ["slow.hidden=8", "world.steps=300", "precision.power=0"]
    return load_config(CONFIGS / "shift.yaml", [f"model={model}", *sizes, *overrides])


@pytest.mark.parametrize("model", ["combined", "combined_learned"])
def test_the_combined_model_runs(model):
    cfg = small(model, "levels.use=[persistence,mean,sequence,linear,full]")
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    built = models.build(model, cfg, stream.obs.shape[1])
    out = online(built, stream.obs)
    assert np.isfinite(out).all() and np.allclose(built.weights.sum(0), 1)


@pytest.mark.parametrize("rest, rounds", [("[linear]", 1), ("[sequence,small]", 2)])
def test_the_combined_model_runs_with_more_rounds(rest, rounds):
    sizes = ["levels.small_hidden=4", f"levels.rounds={rounds}"]
    cfg = small("combined_learned", f"levels.rest={rest}", *sizes)
    stream = generate(cfg["world"], 0)
    seed_everything(0)
    built = models.build("combined_learned", cfg, stream.obs.shape[1])
    assert np.isfinite(online(built, stream.obs)).all() and (built.doubt() >= 0).all()


def test_focus_can_be_switched_off():
    cfg = small("combined", "levels.use=[mean,sequence]", "levels.focus=false")
    built = models.build("combined", cfg, 3)
    online(built, np.random.default_rng(0).normal(size=(30, 3)))
    assert built.levels[1].focus == 1


def test_a_learned_gate_starts_from_the_trust_that_was_earned():
    outs = []
    for model in ("combined", "combined_learned"):
        cfg = small(model, "levels.lr=0")
        stream = generate(cfg["world"], 0)
        seed_everything(0)
        outs.append(online(models.build(model, cfg, stream.obs.shape[1]), stream.obs))
    assert np.allclose(*outs, atol=1e-5)


# ---------------------------------------------------------------- tools that cover some channels


def test_a_tool_gets_no_trust_on_a_channel_it_does_not_cover():
    cover = np.array([[True, True], [True, False]])  # tool 1 says nothing about channel 1
    c = control(2, 2, cover=cover)
    assert np.allclose(c.value(None), [[0.5, 1.0], [0.5, 0.0]])
    w = feed(c, np.random.default_rng(0).normal(size=(200, 2, 2)) * [[1.0, 1.0], [0.1, 9.0]])
    assert (w[:, 1, 1] == 0).all() and np.allclose(w.sum(1), 1)
    assert w[-1, 1, 0] > 0.9  # where it does cover, it can win


def test_an_error_on_a_channel_a_tool_does_not_cover_changes_nothing():
    cover = np.array([[True, True], [True, False]])
    a, b = control(2, 2, cover=cover), control(2, 2, cover=cover)
    errors = np.random.default_rng(0).normal(size=(100, 2, 2))
    wild = errors.copy()
    wild[:, 1, 1] = 1e3
    assert np.allclose(feed(a, errors), feed(b, wild))
