"""Precision: how much each channel's prediction error should count."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from basic_units.units.precision import Precision, Whitener
from basic_units.units.slow import SlowUnit
from basic_units.utils.repro import seed_everything


def precision(n_obs=2, **changes):
    return Precision(n_obs, **{"lr": 0.02, "prior": 0.0, "power": 1.0, **changes})


def feed(p, sds, steps=4000):
    rng = np.random.default_rng(0)
    for _ in range(steps):
        p.learn(torch.tensor(rng.normal(size=len(sds)) * sds, dtype=torch.float32))
    return p


def test_it_learns_each_channels_error_variance():
    p = feed(precision(3), [0.1, 1.0, 3.0])
    assert np.allclose(p.variance(), [0.01, 1.0, 9.0], rtol=0.35)


def test_loss_is_the_gaussian_nll_plus_the_prior():
    p = precision(prior=0.5)
    with torch.no_grad():
        p.log_var[:] = torch.tensor([0.0, 2.0])
    nll = 0.5 * np.array([9.0, 2 + np.exp(-2)])  # errors 3 and 1
    assert p.learn(torch.tensor([3.0, 1.0])) == pytest.approx(nll.mean() + 0.25 * np.mean([0, 4]))


def test_the_prior_stops_it_from_calling_everything_noise():
    held = feed(precision(prior=0.5), [30.0, 30.0]).variance()
    # the slope is zero where (1 - 900 / v) / 2 + log(v) / 2 = 0, which is at v = 147 and not 900
    assert np.allclose(held, 147, rtol=0.2)


@pytest.mark.parametrize("power, ratio", [(0.0, 1.0), (0.5, 10.0), (1.0, 100.0)])
def test_weights_average_one_and_follow_precision_to_the_power(power, ratio):
    p = precision(power=power)
    with torch.no_grad():
        p.log_var[:] = torch.log(torch.tensor([0.01, 1.0]))
    w = p.weights()
    assert w.mean().item() == pytest.approx(1) and (w[0] / w[1]).item() == pytest.approx(ratio)
    assert not w.requires_grad


def slow(n_obs=2, **changes):
    seed_everything(0)
    settings = {"hidden": 8, "dt": 1.0, "tau_init": [1.5, 4.0], "learn_tau": True, "lr": 0.01}
    settings |= {"window": 3, "every": 1, "clip": 1.0, "whiten": False}
    return SlowUnit(n_obs, **{**settings, **changes})


def toy(steps=600, seed=0):
    """Channel 0 alternates and can be learned; channel 1 is pure noise."""
    noise = np.random.default_rng(seed).normal(size=steps)
    return np.stack([np.arange(steps) % 2, noise], axis=1).astype(np.float32)


def test_precision_of_a_noise_channel_falls_behind_a_predictable_one():
    u = slow(precision=precision())
    for o in toy():
        u.step(o)
    predictable, noise = 1 / u.precision.variance()
    assert noise < 2 and predictable > 10 * noise


def test_equal_weights_leave_the_slow_unit_exactly_as_it_was():
    plain, weighted = slow(), slow(precision=precision(power=0.0))
    assert all(np.allclose(plain.step(o), weighted.step(o), atol=1e-5) for o in toy(50))


def test_the_slow_loss_weighs_each_channel():
    u = slow(precision=precision())
    with torch.no_grad():
        u.precision.log_var[:] = torch.log(torch.tensor([0.01, 1.0]))
    u.remember(torch.zeros(8), torch.ones(2))
    target = torch.tensor([0.3, -0.7])
    with torch.no_grad():
        error = u.readout(torch.tanh(u.cell(torch.zeros(8), torch.ones(2)))) - target
    expected = (u.precision.weights() * error**2).mean()
    assert u.loss(target).item() == pytest.approx(expected.item(), rel=1e-5)


def test_whitener_gives_every_channel_about_unit_spread():
    w, rng = Whitener(3, rate=0.01, floor=0.0), np.random.default_rng(0)
    raw = (rng.normal(size=(6000, 3)) * [0.05, 1.0, 4.0] + [0, 3, 0]).astype(np.float32)
    out = np.stack([w(torch.tensor(o)).numpy() for o in raw])
    assert np.allclose(out[3000:].std(0), 1, atol=0.15)


def test_whitener_floor_limits_the_gain_on_a_silent_channel():
    w = Whitener(1, rate=0.1, floor=0.05)
    for _ in range(500):
        out = w(torch.zeros(1))
    assert w(torch.ones(1) * 0.01).item() <= 0.01 / 0.05 and out.item() == 0


def test_whitening_changes_the_input_and_not_what_is_predicted():
    """Predictions stay in raw units: a weak, learnable channel is still predicted at its own size."""
    u = slow(whiten=True, hidden=16, lr=0.02)
    obs = toy(900) * np.float32([0.1, 1.0])
    out = np.array([u.step(o) for o in obs])
    assert ((out[-100:-1, 0] - obs[-99:, 0]) ** 2).mean() < 0.2 * obs[:, 0].var()
