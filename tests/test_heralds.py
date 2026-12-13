"""Finding out which flash announces that another tool will be needed, and how long after."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.heralds import Heralds
from basic_units.trust import TrustControl

LAG = 10


def control(n_obs, heralds=True):
    chosen = Heralds(2, n_obs, proof=10.0, loud=4.0) if heralds else None
    return TrustControl(2, n_obs, memory=500, hold=200, tails=[2, 100], heralds=chosen)


def world(changes=40, hold=60, lag=LAG, seed=0, spread=0):
    """Channel 0 needs tool 0 and tool 1 in turns. Channel 1 flashes `lag` steps before the first
    step of every new phase. Channel 2 flashes as often, but at random. Returns the observations,
    the errors of both tools on all channels, and the first steps of the phases."""
    rng = np.random.default_rng(seed)
    lengths = lag + 30 + rng.geometric(1 / hold, changes)
    starts = np.cumsum(lengths)
    steps = starts[-1] + 50
    obs = rng.normal(size=(steps, 3)) * (1, 0, 0)
    obs[starts - lag + np.rint(spread * rng.normal(size=changes)).astype(int), 1] = 1
    obs[rng.integers(0, steps, changes), 2] = 1
    phase = np.searchsorted(starts, np.arange(steps), side="right") % 2
    errors = rng.normal(size=(steps, 2, 3)) * 0.1  # on channels 1 and 2 both tools are the same
    sizes = np.where(phase[:, None] == np.arange(2), 0.2, 1.0)
    errors[:, :, 0] = rng.normal(size=(steps, 2)) * sizes
    return obs, errors, starts


def live(c, obs, errors):
    """Weights for step t + 1, and the chance of a change there, for every step t."""
    c.value(None)
    weights, leaves = [], []
    for o, e in zip(obs, errors, strict=True):
        c.observe(None, o, None, e, np.ones(3))
        weights.append(c.value(None)[:, 0])
        leaves.append(c.leaves()[:, 0])
    return np.array(weights), np.array(leaves)


def test_it_finds_the_channel_that_announces_the_changes():
    c = control(3)
    live(c, *world()[:2])
    assert [c.heralds.trusted(tool, 0) for tool in (0, 1)] == [1, 1]


def test_it_finds_none_where_flashes_mean_nothing():
    obs, errors, _ = world()
    obs[:, 1] = np.random.default_rng(5).permutation(obs[:, 1])
    c = control(3)
    live(c, obs, errors)
    assert [c.heralds.trusted(tool, 0) for tool in (0, 1)] == [None, None]


@pytest.mark.parametrize("gap", [30, 60])
def test_changes_that_come_in_bursts_do_not_make_a_regular_flash_a_herald(gap):
    """Seven phases of 10 steps, then one of 400, so a change says that another is near. A flash
    that comes every `gap` steps has nothing to do with it."""
    rng = np.random.default_rng(0)
    lengths = np.where(np.arange(160) % 8 == 7, 400, 10)
    starts = np.cumsum(lengths)
    steps = starts[-1]
    phase = np.searchsorted(starts, np.arange(steps), side="right") % 2
    obs = rng.normal(size=(steps, 3)) * (1, 0, 0)
    obs[::gap, 1] = 1
    errors = rng.normal(size=(steps, 2, 3)) * 0.1
    errors[:, :, 0] = rng.normal(size=(steps, 2)) * np.where(phase[:, None] == [0, 1], 0.2, 1.0)
    c = control(3)
    live(c, obs, errors)
    assert [c.heralds.trusted(tool, 0) for tool in (0, 1)] == [None, None]


def test_a_change_is_expected_when_the_lag_has_passed_and_hardly_at_other_times():
    obs, errors, starts = world()
    c = control(3)
    _, leaves = live(c, obs, errors)
    due, early, quiet = [], [], []
    for i, s in enumerate(starts[25:-1], 25):
        tool = i % 2  # in charge until s
        due.append(leaves[s - 2 : s + 1, tool].max())  # row t is about step t + 1
        early.append(leaves[s - LAG : s - 5, tool].max())
        quiet.append(leaves[s - LAG - 15 : s - LAG - 1, tool].mean())
    assert np.median(due) > 0.2 and np.median(early) < 0.05 and np.median(quiet) < 0.005


@pytest.mark.parametrize("lag", [1, 10, 40])
def test_with_a_signal_trust_is_there_sooner(lag):
    obs, errors, starts = world(lag=lag)
    first = {}
    for heralds in (False, True):
        w, _ = live(control(3, heralds), obs, errors)
        new = [(i + 1) % 2 for i in range(len(starts))]
        first[heralds] = np.mean([w[s - 1, new[i]] for i, s in enumerate(starts) if i >= 25])
    assert first[False] < 0.1 and first[True] > {1: 0.8, 10: 0.5, 40: 0.15}[lag]


def test_a_change_that_comes_by_chance_after_a_flash_does_not_spoil_the_lag():
    """Every tenth flash comes 3 steps before the change instead of 40."""
    obs, errors, starts = world(lag=40, changes=50)
    for s in starts[9::10]:
        obs[s - 40, 1], obs[s - 3, 1] = 0, 1
    c = control(3)
    live(c, obs, errors)
    for tool in (0, 1):
        assert c.heralds.lag(1, tool, 0) == pytest.approx(40, abs=3)
        assert c.heralds._law((1, tool, 0))[1] < 0.15


def test_it_learns_how_often_a_flash_means_nothing_and_stops_waiting():
    """Every phase also has a flash that nothing follows, right after it began."""
    obs, errors, starts = world(lag=10, hold=80)
    for s in starts[:-1]:
        obs[s + 2, 1] = 1
    c = control(3)
    live(c, obs, errors)
    tool = int(c.trust[:, 0].argmax())
    assert c.heralds.trusted(tool, 0) == 1
    assert 0.3 < c.heralds._law((1, tool, 0))[2] < 0.7
    obs[:] = 0  # one more flash, and the phase just goes on
    obs[0, 1] = 1
    quiet = np.random.default_rng(1).normal(size=(60, 2, 3)) * 0.1
    quiet[:, 1 - tool, 0] *= 10
    _, leaves = live(c, obs[:60], quiet)
    assert leaves[5:14, tool].max() > 0.05 and leaves[40:, tool].max() < 0.02


def test_without_a_signal_it_behaves_as_if_there_were_no_heralds():
    obs, errors, _ = world()
    obs[:, 1:] = 0
    assert np.allclose(*(live(control(3, h), obs, errors)[0] for h in (False, True)))


def test_it_remembers_when_the_change_really_came_and_not_when_it_was_noticed():
    """The lag it learns is the lag of the world, though a change is noticed a few steps late."""
    c = control(3)
    live(c, *world(lag=20)[:2])
    for tool in (0, 1):
        assert c.heralds.lag(1, tool, 0) == pytest.approx(20, abs=1.5)
