"""The reliability gate: weighs the fast unit by how well it has been doing."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.gate import ReliabilityGate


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
