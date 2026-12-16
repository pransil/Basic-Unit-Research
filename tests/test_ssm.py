"""State-space units driven by innovations (units/ssm.py): a rule identifier (a Kalman filter over the
weights of a dictionary of features) and a periodic unit with two gains (a switching seasonal model)."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.ssm import PeriodicUnit, RuleUnit


def gated_stream(steps: int, seed: int) -> np.ndarray:
    """Channel 0 noise, channel 1 a lamp that flips now and then, channel 2 = channel 0 one step
    later, upside down while the lamp is off (the echo rule of world/extra.py)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=steps)
    lamp = (np.cumsum(rng.random(steps) < 1 / 50) % 2).astype(float)
    echo = np.concatenate([[0.0], (x * (2 * lamp - 1))[:-1]])
    return np.stack([x, lamp, echo], axis=1)


def test_the_rule_unit_returns_a_mean_and_a_positive_variance_per_target():
    unit = RuleUnit(3, targets=[2], warm=20)
    for row in gated_stream(60, 0):
        p = unit.step(row)
        assert p.mean.shape == (1,) and p.var.shape == (1,)
        assert np.all(p.var > 0) and np.all(np.isfinite(p.mean))


def test_the_rule_unit_takes_as_gates_the_channels_that_show_two_values_while_it_warms_up():
    unit = RuleUnit(3, targets=[2], warm=50)
    for row in gated_stream(60, 1):
        unit.step(row)
    assert list(unit.gates) == [1]
    assert unit.n_features == 1 + 3 + 3  # constant, the channels, each channel times the gate


def test_the_rule_unit_learns_a_rule_gated_by_a_lamp_and_says_which_it_is():
    xs = gated_stream(1500, 2)
    unit = RuleUnit(3, targets=[2], warm=50)
    errors = []
    for t in range(len(xs) - 1):
        p = unit.step(xs[t])
        errors.append((p.mean[0] - xs[t + 1, 2]) ** 2)
    assert np.mean(errors[-300:]) < 1e-3 * xs[:, 2].var()
    rule = unit.rule(0, top=2)  # echo = -x + 2 x * lamp
    assert {name for name, _, _ in rule} == {"x0", "x0*x1"}
    weights = {name: (w, sd) for name, w, sd in rule}
    assert weights["x0"][0] == pytest.approx(-1, abs=0.02)
    assert weights["x0*x1"][0] == pytest.approx(2, abs=0.02)
    assert all(sd < 0.05 for _, sd in weights.values())


def test_the_rule_unit_with_no_focus_learns_nothing():
    xs = gated_stream(300, 3)
    unit = RuleUnit(3, targets=[2], warm=50)
    for row in xs[:100]:
        unit.step(row)
    before = unit.weights.copy()
    unit.focus = np.zeros(3)
    for row in xs[100:200]:
        unit.step(row)
    assert np.allclose(unit.weights, before)


def test_the_innovation_is_the_error_in_units_of_its_own_spread():
    unit = RuleUnit(3, targets=[2], warm=20)
    xs = gated_stream(100, 5)
    for t in range(len(xs) - 1):
        p = unit.step(xs[t])
    unit.step(xs[-1])
    z = (xs[-1, 2] - p.mean[0]) / np.sqrt(p.var[0])
    assert unit.innovation[0] == pytest.approx(z)


# ---------------------------------------------------------------- periodic unit


def switching_sequence(steps: int, seed: int, period: int = 5, hold: int = 300):
    """x = sqrt(share) * pattern + sqrt(1 - share) * noise, share 0.95 or 0.05 in turns (shift.py)."""
    rng = np.random.default_rng(seed)
    pattern = rng.normal(size=period)
    pattern = (pattern - pattern.mean()) / pattern.std()
    seq = pattern[np.arange(steps + 1) % period]
    high = (np.arange(steps + 1) // hold) % 2 == 0
    share = np.where(high, 0.95, 0.05)
    x = np.sqrt(share) * seq + np.sqrt(1 - share) * rng.normal(size=steps + 1)
    return x[:, None], np.sqrt(share) * seq


def test_the_periodic_unit_returns_a_mean_and_a_positive_variance_and_chances_in_range():
    unit = PeriodicUnit(2, periods=range(1, 8))
    rng = np.random.default_rng(0)
    for row in rng.normal(size=(50, 2)):
        p = unit.step(row)
        assert p.mean.shape == (2,) and np.all(p.var > 0)
        assert np.all((unit.high >= 0) & (unit.high <= 1))
        assert unit.belief.sum(1) == pytest.approx(np.ones(2))


@pytest.mark.slow
def test_the_periodic_unit_finds_the_period_and_keeps_the_pattern_through_the_chance_phase():
    x, expected = switching_sequence(3000, 1)
    unit = PeriodicUnit(1, periods=range(1, 9))
    preds = np.array([unit.step(row).mean[0] for row in x[:-1]])
    assert unit.periods[unit.belief[0].argmax()] == 5
    late = slice(2000, 3000)
    mine = ((preds[late] - x[1:][late, 0]) ** 2).mean()
    best = ((expected[1:][late] - x[1:][late, 0]) ** 2).mean()
    excess = mine - best
    assert excess < 0.03 * x[:, 0].var()


def test_the_periodic_unit_is_deterministic():
    x, _ = switching_sequence(400, 2)
    a, b = PeriodicUnit(1, periods=range(1, 7)), PeriodicUnit(1, periods=range(1, 7))
    for row in x:
        assert np.array_equal(a.step(row).mean, b.step(row).mean)


# ---------------------------------------------------------------- as tools of the router


def test_the_rule_and_periodic_units_are_tools_that_cover_every_channel_and_the_rule_takes_focus():
    from basic_units.tools import make_unit_tool
    from basic_units.utils.config import load_config
    from basic_units.world.generator import layout

    cfg = load_config("configs/units.yaml", ["world.steps=300"])
    groups = layout(cfg["world"])
    n_obs = max(g.stop for g in groups.values())
    rule = make_unit_tool("rule", cfg, groups, n_obs)
    periodic = make_unit_tool("periodic", cfg, groups, n_obs)
    assert rule.covers.all() and periodic.covers.all()
    assert "focus" in vars(rule) and rule.seeks
    assert "focus" not in vars(periodic)
    rule.focus = np.zeros(n_obs)
    rule.step(np.ones(n_obs))
    assert np.array_equal(rule.unit.focus, np.zeros(n_obs))
