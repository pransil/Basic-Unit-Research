"""Bayesian online changepoint detection: a posterior over how long the current regime has lasted."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.change import ChangeDetector
from basic_units.world.probes import change


def run(det, xs):
    return [det.step(np.atleast_1d(x)) for x in xs]


def test_the_run_length_posterior_sums_to_one_and_stays_within_its_cap():
    det = ChangeDetector(1, hazard=0.01, max_run=50)
    for x in np.random.default_rng(0).normal(size=300):
        det.step(np.array([x]))
        assert det.posterior.sum() == pytest.approx(1.0)
        assert len(det.posterior) <= 50


def test_on_steady_noise_it_rarely_signals_a_change_and_the_run_grows():
    det = ChangeDetector(1, hazard=1 / 500)
    signals = []
    for x in np.random.default_rng(1).normal(0, 0.5, 1000):
        det.step(np.array([x]))
        signals.append(det.change_prob())
    assert np.mean(signals[50:]) < 0.05
    assert det.run_length() > 400  # capped at max_run = 500


def test_a_big_jump_is_signalled_within_three_steps():
    xs = np.concatenate([np.zeros(300), np.full(20, 3.0)]) + np.random.default_rng(2).normal(
        0, 0.3, 320
    )
    det = ChangeDetector(1, hazard=1 / 500)
    signals = []
    for x in xs:
        det.step(np.array([x]))
        signals.append(det.change_prob())
    assert max(signals[300:303]) > 0.5
    assert max(signals[100:299]) < 0.5


def test_predicted_variance_matches_the_noise_in_a_long_regime():
    det = ChangeDetector(1, hazard=1 / 1000)
    for x in np.random.default_rng(3).normal(2.0, 0.5, 2000):
        p = det.step(np.array([x]))
    assert p.mean[0] == pytest.approx(2.0, abs=0.1)
    # noise, plus a small share for a new regime that may start on the next step
    assert 0.2 < p.var[0] < 0.45


def test_channels_share_one_run_length():
    rng = np.random.default_rng(4)
    xs = rng.normal(0, 0.3, (400, 2))
    xs[200:, 1] += 3.0  # only one channel jumps
    det = ChangeDetector(2, hazard=1 / 500)
    for x in xs[:205]:
        det.step(x)
    assert det.run_length() < 10


def test_it_tracks_a_jumping_level_better_than_a_running_mean():
    w = change(2000, seed=0)
    det, mean, sq_det, sq_mean = ChangeDetector(1, hazard=1 / 500), 0.0, [], []
    for t in range(len(w.obs) - 1):
        p = det.step(w.obs[t])
        mean += 0.02 * (w.obs[t, 0] - mean)
        sq_det.append((p.mean[0] - w.level[t + 1]) ** 2)
        sq_mean.append((mean - w.level[t + 1]) ** 2)
    assert np.mean(sq_det) < 0.5 * np.mean(sq_mean)


def test_a_new_regime_starts_near_the_last_level_so_jumps_far_from_zero_are_caught():
    rng = np.random.default_rng(6)
    xs = np.concatenate([np.full(300, 20.0), np.full(30, 21.0)]) + rng.normal(0, 0.3, 330)
    det = ChangeDetector(1, hazard=1 / 500)
    runs = []
    for x in xs:
        det.step(np.array([x]))
        runs.append(det.run_length())
    assert runs[310] < 15  # the jump at 300 was found
