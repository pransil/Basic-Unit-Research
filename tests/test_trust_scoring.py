"""Trust scored by each tool's own predictive distribution (architecture review P1 pilot).

scoring = "usual"  as before: Student's t around each tool's usual error while trusted
scoring = "own"    a tool that returns its own variance is scored by that Gaussian density
scoring = "cells"  as "own", and on a channel that takes few values, by the chance a tool gave the
                   observed value's cell, never less than a floor
"""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.levels import Levels
from basic_units.trust import TrustControl


def control(n_tools, n_obs, **settings):
    return TrustControl(
        n_tools, n_obs, **({"memory": 500, "hold": 200, "tails": [2, 5, 100]} | settings)
    )


def flash_world(steps, seed):
    """One channel that flashes for one step. Its chance on the next step is 0.5 at every 25th step
    and 0.002 otherwise: a tool that knows when is worth much, but only on few steps."""
    rng = np.random.default_rng(seed)
    chance = np.where(np.arange(steps) % 25 == 24, 0.5, 0.002)
    x = np.zeros(steps)
    x[1:] = rng.random(steps - 1) < chance[:-1]
    return x, chance


def run_flash(scoring, steps=1500, seed=0):
    """Tool 0 is persistence (no variance of its own), tool 1 gives the chance (Bernoulli)."""
    x, chance = flash_world(steps, seed)
    c = control(2, 1, scoring=scoring)
    trust = []
    for t in range(1, steps):
        parts = np.array([[x[t - 1]], [chance[t - 1]]])
        c.tool_var = np.array([[np.inf], [chance[t - 1] * (1 - chance[t - 1])]])
        c.bernoulli = np.array([False, True])
        target = x[t : t + 1]
        c.observe(parts, target, target, target - parts, np.ones(1))
        trust.append(c.value(None)[:, 0])
    return np.array(trust), c


def test_scoring_must_be_known():
    with pytest.raises(ValueError):
        control(2, 1, scoring="squares")


def test_with_usual_scoring_persistence_takes_a_flash_channel():
    """The weak spot of units-in-router.md, in miniature."""
    trust, _ = run_flash("usual")
    assert trust[750:, 0].mean() > 0.7


def test_with_cells_scoring_the_tool_that_knows_the_chance_takes_a_flash_channel():
    trust, _ = run_flash("cells")
    assert trust[750:, 1].mean() > 0.8


def test_a_chance_scored_on_cells_is_never_above_one():
    _, c = run_flash("cells", steps=600)
    assert c.discrete[0] and (c.logp <= 1e-12).all()


def test_the_floor_bounds_what_one_step_can_cost():
    _, c = run_flash("cells", steps=600)
    assert (c.logp >= np.log(c.floor / 2) - 1e-9).all()


def test_a_channel_with_many_values_is_scored_by_density():
    rng = np.random.default_rng(1)
    c = control(2, 1, scoring="cells")
    for _ in range(300):
        y = rng.normal(size=1)
        parts = np.zeros((2, 1))
        c.tool_var = np.array([[np.inf], [1.0]])
        c.bernoulli = np.array([False, False])
        v = c.calibration[1, 0]  # scored with the calibration from before the step
        c.observe(parts, y, y, y - parts, np.ones(1))
        c.value(None)
    assert not c.discrete[0]
    density = -0.5 * np.log(2 * np.pi * v) - y[0] ** 2 / (2 * v)
    assert c.logp[1, 0] == pytest.approx(density)


def test_own_variance_is_calibrated_by_the_errors_it_meets():
    """A tool that says variance 0.1 but errs with variance 1 learns a factor of about 10."""
    rng = np.random.default_rng(2)
    c = control(2, 1, scoring="own", memory=200)
    for _ in range(2000):
        y = rng.normal(size=1)
        parts = np.zeros((2, 1))
        c.tool_var = np.array([[np.inf], [0.1]])
        c.bernoulli = np.array([False, False])
        c.observe(parts, y, y, y - parts, np.ones(1))
        c.value(None)
    assert 6 < c.calibration[1, 0] < 15


class _Tool:
    def __init__(self, var, family=""):
        self.var, self.family, self.cost = np.full(2, var), family, 0

    def step(self, obs, target=None):
        return np.zeros(len(obs))


def test_levels_hand_each_tool_s_own_variance_to_the_control():
    c = control(2, 2, scoring="own")
    lv = Levels([_Tool(np.inf), _Tool(0.3, "bernoulli")], 2, "mixture", c)
    for x in np.random.default_rng(0).random((3, 2)):
        lv.step(x)
    assert np.isinf(c.tool_var[0]).all() and np.allclose(c.tool_var[1], 0.3)
    assert list(c.bernoulli) == [False, True]


def test_the_pairer_tool_says_it_gives_chances():
    from basic_units.tools import UnitTool
    from basic_units.units.pairer import Pairer

    assert UnitTool(Pairer(3, [0, 1, 2]), 3, None, [0, 1, 2]).family == "bernoulli"
