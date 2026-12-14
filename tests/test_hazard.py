"""The hazard unit: per-step chance that an effect comes now, given the time since its cue."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.hazard import HazardUnit
from basic_units.units.predict import bernoulli_bits
from basic_units.world.probes import delay_pmf, delays


def feed(unit, obs):
    return np.array([unit.step(o).mean[0] for o in obs])


def test_delay_pmf_sums_to_one_and_peaks_near_the_mean():
    pmf = delay_pmf(30, 0.3, 400)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-6)
    assert 25 <= np.argmax(pmf) <= 31


def test_the_probe_oracle_matches_how_often_effects_come():
    w = delays(100000, [30.0], seed=0)
    assert w.chance[:-1, 1].sum() == pytest.approx(w.obs[1:, 1].sum(), rel=0.08)


def test_before_any_delay_is_known_it_predicts_the_base_rate_of_effects():
    unit = HazardUnit(cue=0, effect=1)
    obs = np.zeros((100, 2))
    obs[[10, 50, 90], 1] = 1  # effects with no cue
    out = feed(unit, obs)
    assert out[-1] == pytest.approx(3 / 100, rel=0.3)
    assert unit.delays_seen == 0


def test_it_learns_the_mean_and_spread_of_the_log_delay():
    w = delays(30000, [30.0], seed=1)
    unit = HazardUnit(cue=0, effect=1)
    feed(unit, w.obs)
    mean, spread = unit.expects()
    assert mean == pytest.approx(30, rel=0.1)
    assert spread == pytest.approx(0.3, rel=0.25)


def test_it_learns_how_often_an_effect_never_comes():
    w = delays(40000, [30.0], seed=2, omit=0.4)
    unit = HazardUnit(cue=0, effect=1)
    feed(unit, w.obs)
    assert unit.omission() == pytest.approx(0.4, abs=0.12)


def test_a_cue_whose_effect_is_long_overdue_stops_counting():
    unit = HazardUnit(cue=0, effect=1)
    obs = np.zeros((400, 2))
    for t in (0, 100, 200):
        obs[t, 0], obs[t + 10, 1] = 1, 1
    obs[300, 0] = 1  # never followed
    out = feed(unit, obs)
    assert out[310] > out[399] and unit.pending == []


def test_its_bits_on_the_effect_come_close_to_the_oracle():
    w = delays(30000, [30.0], seed=3, omit=0.2)
    unit = HazardUnit(cue=0, effect=1)
    p = feed(unit, w.obs)
    eff = w.obs[1:, 1] > 0
    half = len(eff) // 2
    rate = eff[:half].mean()

    def bits(chances):
        return sum(bernoulli_bits(e, c) for e, c in zip(eff[half:], chances[half:-1], strict=True))

    base, ours, best = bits(np.full(len(p), rate)), bits(p), bits(w.chance[:, 1])
    assert base - ours > 0.8 * (base - best)


def test_an_omitted_effect_does_not_teach_a_delay_to_an_older_cue():
    w = delays(40000, [30.0], seed=0, omit=0.3)  # matched oldest-first, this seed learned ~100
    unit = HazardUnit(cue=0, effect=1)
    feed(unit, w.obs)
    assert unit.expects()[0] == pytest.approx(30, rel=0.1)
