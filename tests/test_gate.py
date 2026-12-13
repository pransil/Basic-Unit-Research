"""The reliability gate: weighs the fast unit by how well it has been doing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from basic_units.units.gate import LearnedGate, ReliabilityGate


def test_gate_starts_undecided():
    assert ReliabilityGate(3, rate=0.1, per_channel=False).value().tolist() == [0.5, 0.5, 0.5]


def test_gate_is_the_inverse_variance_weight():
    g = ReliabilityGate(2, rate=1.0, per_channel=False)  # rate 1: only the last error counts
    g.update(slow_error=np.array([1.0, 1.0]), fast_error=np.array([2.0, 0.0]))
    # mean squared errors: slow 1, slow+fast 2 -> weight (1/2) / (1/1 + 1/2) = 1/3
    assert np.allclose(g.value(), 1 / 3)


def test_per_channel_gate_trusts_each_channel_by_its_own_record():
    g = ReliabilityGate(2, rate=1.0, per_channel=True)
    g.update(slow_error=np.array([1.0, 1.0]), fast_error=np.array([3.0, 0.0]))
    assert g.value() == pytest.approx([0.1, 1.0])


def test_gate_stays_in_zero_one_for_any_errors():
    rng = np.random.default_rng(0)
    for per_channel in (False, True):
        g = ReliabilityGate(4, rate=0.3, per_channel=per_channel)
        for _ in range(200):
            g.update(rng.normal(size=4) * 10.0 ** rng.integers(-8, 8), rng.normal(size=4) * 0)
            g.update(rng.normal(size=4) * 0, rng.normal(size=4) * 10.0 ** rng.integers(-8, 8))
            assert ((g.value() >= 0) & (g.value() <= 1)).all()


def test_gate_moves_toward_whichever_is_better():
    g = ReliabilityGate(1, rate=0.05, per_channel=False)
    for _ in range(100):
        g.update(np.array([1.0]), np.array([0.1]))
    assert g.value()[0] > 0.9
    for _ in range(200):
        g.update(np.array([0.1]), np.array([1.0]))
    assert g.value()[0] < 0.1


# ---------------------------------------------------------------- the learned gate


def learned(n_context=2, n_obs=3, **changes):
    torch.manual_seed(0)
    settings = {"hidden": 8, "lr": 0.02, "per_channel": True}
    return LearnedGate(n_context, n_obs, **{**settings, **changes})


def test_learned_gate_starts_undecided_whatever_it_sees():
    assert learned().value(np.array([5.0, -3.0])).tolist() == [0.5, 0.5, 0.5]
    assert learned(per_channel=False).value(np.zeros(2)).tolist() == [0.5, 0.5, 0.5]


def test_learned_gate_takes_one_step_down_the_prediction_loss():
    """The loss is that of slow + g x read; with a tiny rate the step must lower it."""
    g, context = learned(lr=1e-3), np.array([1.0, 0.5])
    slow, fast, scale = np.array([1.0, 2, 0]), np.array([0.0, 3, 0]), np.array([1.0, 4, 1])

    def loss():
        v = g.value(context)
        return (((1 - v) * slow + v * fast) ** 2 / scale).mean()

    before = loss()
    assert g.update(slow, fast, scale) == pytest.approx(before)
    assert loss() < before


def test_learned_gate_opens_only_in_the_context_where_the_fast_unit_helps():
    g = learned(n_obs=1)
    for _ in range(400):
        g.value(np.array([1.0, 0.0]))
        g.update(np.ones(1), np.zeros(1), np.ones(1))  # here the fast unit is right
        g.value(np.array([0.0, 1.0]))
        g.update(np.zeros(1), np.ones(1), np.ones(1))  # here the slow unit is
    assert g.value(np.array([1.0, 0.0]))[0] > 0.9 and g.value(np.array([0.0, 1.0]))[0] < 0.1


def test_learned_gate_stays_in_zero_one_for_huge_inputs():
    g = learned()
    for size in (1e6, -1e6):
        v = g.value(np.full(2, size))
        g.update(np.full(3, size), np.zeros(3), np.ones(3))
        assert np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()
    assert np.isfinite(g.value(np.ones(2))).all()
