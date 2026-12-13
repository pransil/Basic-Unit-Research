"""Extra channels whose simplest sufficient predictor is known by construction."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from basic_units import eval as ev
from basic_units.utils.config import load_config
from basic_units.world.extra import LINEAR, MEAN, NONLINEAR, PERSISTENCE
from basic_units.world.generator import generate

WORLD = load_config(Path(__file__).parents[1] / "configs" / "base.yaml")["world"]
ALL = {"steady": 2000, "drift": 0.002, "chaos": 3.99, "regime": 5000}


def world(steps=3000, **extra):
    cfg = copy.deepcopy(WORLD)
    cfg["steps"] = steps
    cfg["extra"] |= extra
    return cfg


def channel(stream, name):
    return stream.obs[:, stream.groups[name].start]


def test_extra_channels_leave_everything_else_as_it_was():
    plain, more = generate(world(), 3), generate(world(**ALL), 3)
    n = plain.obs.shape[1]
    assert more.obs.shape[1] == n + 4
    assert np.array_equal(plain.obs, more.obs[:, :n])
    assert np.array_equal(plain.oracle, more.oracle[:, :n])
    assert plain.needed.keys() == {"noise"}


def test_the_same_seed_gives_the_same_extra_channels():
    a, b, c = (generate(world(**ALL), s).obs[:, -4:] for s in (0, 0, 1))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_turning_one_extra_channel_off_leaves_the_others_as_they_were():
    both, one = generate(world(steady=200, chaos=3.99), 0), generate(world(chaos=3.99), 0)
    assert np.array_equal(channel(both, "chaos"), channel(one, "chaos"))


def test_steady_holds_for_about_the_mean_hold():
    x = channel(generate(world(60000, steady=200), 0), "steady")
    assert set(np.unique(x)) == {0, 1}
    assert 60000 / np.count_nonzero(np.diff(x)) == pytest.approx(200, rel=0.2)


def test_drift_moves_at_its_slope_within_bounds():
    x = channel(generate(world(20000, drift=0.002), 0), "drift")
    smooth = np.convolve(x, np.ones(200) / 200, "valid")
    assert np.abs(smooth).max() < 1.1
    assert np.median(np.abs(smooth[200:] - smooth[:-200])) == pytest.approx(0.4, rel=0.15)


def test_chaos_follows_its_rule_but_a_linear_model_of_8_steps_explains_little():
    x = channel(generate(world(20000, chaos=3.99), 0), "chaos").astype(float)
    assert np.allclose(x[1:], 3.99 * x[:-1] * (1 - x[:-1]), atol=1e-5)
    lags = np.stack([x[7 - i : len(x) - 1 - i] for i in range(8)] + [np.ones(len(x) - 8)], axis=1)
    left = x[8:] - lags @ np.linalg.lstsq(lags, x[8:], rcond=None)[0]
    assert left.var() > 0.9 * x.var()


def test_regime_alternates_between_holding_and_chaos():
    stream = generate(world(30000, regime=5000), 0)
    x, needed = channel(stream, "regime"), stream.needed["regime"]
    still = np.diff(x) == 0
    assert still[needed[:-1] == PERSISTENCE].mean() > 0.999
    assert still[needed[:-1] == NONLINEAR].mean() < 0.01
    lengths = np.diff(np.flatnonzero(np.diff(needed)))
    assert ((lengths >= 4000) & (lengths <= 6000)).all() and len(lengths) >= 3


def test_needed_levels_are_given_for_every_step():
    needed = generate(world(**ALL), 0).needed
    assert {k: set(v) for k, v in needed.items() if k != "regime"} == {
        "noise": {MEAN},
        "steady": {PERSISTENCE},
        "drift": {LINEAR},
        "chaos": {NONLINEAR},
    }
    assert all(len(v) == 3000 for v in needed.values())


def test_the_oracle_is_at_least_as_good_as_persistence_on_every_extra_channel():
    stream = generate(world(20000, **ALL), 0)
    oracle, persistence = ev.errors(stream.oracle, stream), ev.errors(stream.obs, stream)
    for name in ALL:
        assert oracle[name].mean() <= persistence[name].mean() + 1e-9


def test_the_summary_scores_every_extra_channel():
    stream = generate(world(**ALL), 0)
    best, naive = ev.summary(stream.oracle, stream), ev.summary(stream.obs, stream)
    for name in ("drift", "chaos"):
        assert best[f"late/skill/{name}"] == pytest.approx(1)
        assert naive[f"late/skill/{name}"] == pytest.approx(0)
        assert best[f"late/mse/{name}"] < naive[f"late/mse/{name}"]


def test_excess_is_0_for_the_oracle_and_1_for_predicting_the_mean():
    stream = generate(world(20000, **ALL), 0)
    flat = np.broadcast_to(stream.obs[10000:].mean(0), stream.obs.shape).astype(np.float32)
    best, mean = ev.summary(stream.oracle, stream), ev.summary(flat, stream)
    groups = ["retina", "lamps", "noise", "steady", "drift", "chaos", "regime"]
    assert all(abs(best[f"late/excess/{g}"]) < 1e-9 for g in groups)
    assert mean["late/excess/noise"] == pytest.approx(0, abs=0.01)
    assert mean["late/excess/chaos"] == pytest.approx(1, abs=0.02)
    assert mean["late/excess/mean"] == pytest.approx(
        np.mean([mean[f"late/excess/{g}"] for g in groups])
    )
