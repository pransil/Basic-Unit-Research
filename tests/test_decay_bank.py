"""A fixed bank of decay filters with a recursive least squares readout: no backprop through time."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.decay_bank import DecayBank, log_taus
from basic_units.units.predict import VAR_FLOOR
from basic_units.world.probes import delays


def test_log_taus_are_log_spaced_and_start_at_one():
    taus = log_taus(1, 1000, 4)
    assert taus == pytest.approx([1, 10, 100, 1000])


def test_traces_follow_the_euler_step_of_a_leak():
    bank = DecayBank(1, taus=[1.0, 4.0])
    bank.step(np.array([1.0]))
    assert bank.traces.ravel() == pytest.approx([1.0, 0.25])
    bank.step(np.array([0.0]))
    assert bank.traces.ravel() == pytest.approx([0.0, 0.25 * 0.75])


def test_a_chain_of_leaks_peaks_later_with_each_stage():
    bank = DecayBank(1, taus=[10.0], order=4)
    history = []
    for t in range(200):
        bank.step(np.array([1.0 if t == 0 else 0.0]))
        history.append(bank.traces[:, 0].copy())
    peaks = np.argmax(np.array(history), axis=0)
    assert list(peaks) == sorted(peaks) and peaks[0] == 0
    assert peaks[3] == pytest.approx(30, abs=5)


def test_the_readout_is_the_ridge_solution_on_the_features():
    rng = np.random.default_rng(0)
    bank = DecayBank(2, taus=[1.0, 3.0, 9.0], ridge=0.5)
    feats, targets = [], []
    xs = rng.normal(size=(200, 2))
    for t, x in enumerate(xs):
        if t:
            targets.append(x)
        bank.step(x)
        feats.append(bank.features().copy())
    a, y = np.array(feats[:-1]), np.array(targets)
    w = np.linalg.solve(a.T @ a + 0.5 * np.eye(a.shape[1]), a.T @ y)
    assert bank.weights == pytest.approx(w, abs=1e-6)


def test_variance_is_positive_and_falls_as_a_deterministic_rule_is_learned():
    bank = DecayBank(1, taus=[1.0, 2.0])
    out = [bank.step(np.array([float(t % 2)])) for t in range(400)]
    assert all(p.var.min() >= VAR_FLOOR for p in out)
    assert out[-1].var[0] < out[10].var[0] / 10


def test_the_bank_learns_a_delay_of_30_steps_that_a_short_window_cannot_see():
    w = delays(8000, [30.0], seed=0)
    effect = w.obs[:, 1].astype(float)
    bank = DecayBank(2, taus=log_taus(1, 120, 12), targets=[1], order=3)
    preds = np.array([bank.step(o).mean[0] for o in w.obs])
    late = slice(4000, len(effect) - 1)

    def skill(p):
        return 1 - ((p[late] - effect[1:][late]) ** 2).mean() / effect[1:][late].var()

    assert skill(w.chance[:, 1]) > 0.03  # what knowing the rule is worth
    assert skill(preds) > 0.4 * skill(w.chance[:, 1])
