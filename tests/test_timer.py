"""Learning when something happens: delays with a mean, a sequential pattern and chance."""

from __future__ import annotations

import math

import numpy as np
import pytest

from basic_units.units.timer import Timer
from basic_units.world.delays import Delays, draw


def test_delays_have_the_mean_and_spread_asked_for():
    d = draw(mean=300, spread=0.3, pattern=0.5, n=8000, rng=np.random.default_rng(0))
    logs = np.log(d.steps)
    assert math.exp(logs.mean()) == pytest.approx(300, rel=0.03)
    assert logs.std() == pytest.approx(0.3, rel=0.05)


@pytest.mark.parametrize("share", [0.0, 0.5, 0.9])
def test_the_pattern_holds_its_share_of_the_variance_and_the_rest_is_chance(share):
    d = draw(mean=3000, spread=0.3, pattern=share, n=8000, rng=np.random.default_rng(1))
    left = (np.log(d.steps) - d.expected).var()
    assert left / 0.3**2 == pytest.approx(1 - share, abs=0.04)


def test_delays_are_whole_steps_of_at_least_one():
    d = draw(mean=3, spread=0.5, pattern=0.5, n=500, rng=np.random.default_rng(0))
    assert d.steps.dtype.kind == "i" and d.steps.min() >= 1


def lived(timer: Timer, d: Delays) -> Timer:
    for delay in d.steps:
        timer.learn(int(delay))
    return timer


def test_two_examples_are_enough_for_a_first_guess():
    timer = Timer("stack")
    assert timer.expects() is None
    timer.learn(300)
    timer.learn(340)
    mean, _ = timer.expects()
    assert 290 < mean < 350


@pytest.mark.parametrize("structure", ["mix", "stack", "greedy"])
def test_the_spread_shrinks_to_the_part_that_is_chance(structure):
    d = draw(mean=300, spread=0.3, pattern=0.9, n=300, rng=np.random.default_rng(0))
    _, spread = lived(Timer(structure), d).expects()
    assert spread == pytest.approx(0.3 * math.sqrt(0.1), rel=0.35)


def test_the_hazard_rises_around_the_expected_time_and_adds_up_to_the_whole_distribution():
    d = draw(mean=100, spread=0.1, pattern=0.0, n=200, rng=np.random.default_rng(0))
    timer = lived(Timer("stack"), d)
    hazard = np.array([timer.hazard(k) for k in range(400)])
    assert hazard[50] < 1e-4 and hazard[100] > 20 * hazard[70]
    still_waiting = np.cumprod(1 - hazard)
    assert ((hazard >= 0) & (hazard <= 1)).all() and still_waiting[300] < 1e-6


def test_waiting_halves_at_the_expected_delay():
    """The hazard is the chance given the wait so far. Without that, 61% would still be waiting."""
    d = draw(mean=100, spread=0.1, pattern=0.0, n=200, rng=np.random.default_rng(0))
    timer = lived(Timer("stack"), d)
    still_waiting = np.cumprod([1 - timer.hazard(k) for k in range(150)])
    assert still_waiting[round(timer.expects()[0] - 1.5)] == pytest.approx(0.5, abs=0.03)
    assert still_waiting[-1] < 0.01


def test_surprise_is_lower_for_a_likely_delay():
    d = draw(mean=100, spread=0.1, pattern=0.0, n=100, rng=np.random.default_rng(0))
    timer = lived(Timer("greedy"), d)
    assert timer.surprise(100) < timer.surprise(130) < timer.surprise(200)


def test_time_scale_does_not_matter():
    """A delay pattern ten times slower is learned just as well, in the same number of events."""
    left = []
    for mean in (300, 3000):
        d = draw(mean=mean, spread=0.3, pattern=0.8, n=200, rng=np.random.default_rng(5))
        left.append(lived(Timer("greedy"), d).expects()[1])
    assert left[0] == pytest.approx(left[1], rel=0.1)
