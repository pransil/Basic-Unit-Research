"""The fast unit: a bank of one-shot memories that fade."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.fast import FastUnit


def bank(**changes):
    settings = {"capacity": 4, "temp": 0.1, "gamma": 0.9, "s_min": 0.05}
    return FastUnit(n_key=2, n_obs=3, **{**settings, **changes})


def test_an_empty_bank_reads_zero():
    assert bank().read(np.ones(2)).tolist() == [0, 0, 0]


def test_an_exact_key_returns_the_stored_value_after_one_write():
    b = bank()
    b.write(np.array([1.0, 0.0]), np.array([1.0, 2.0, 3.0]))
    b.write(np.array([0.0, 5.0]), np.array([-9.0, -9.0, -9.0]))
    assert np.allclose(b.read(np.array([1.0, 0.0])), [1, 2, 3], atol=1e-6)


def test_read_is_the_strength_weighted_softmax_over_similarity():
    b = bank(temp=2.0)
    b.write(np.array([0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    b.write(np.array([1.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    b.strength[:2] = [0.5, 0.8]
    # squared distances to (1, 0) are 1 and 1, so the softmax is (1/2, 1/2)
    assert np.allclose(b.read(np.array([1.0, 0.0])), [0.25, 0.4, 0])
    # to (0, 0) they are 0 and 2: softmax of (0, -1)
    w = np.exp([0, -1]) / np.exp([0, -1]).sum()
    assert np.allclose(b.read(np.zeros(2)), [0.5 * w[0], 0.8 * w[1], 0])


def test_strength_follows_the_fixed_decay():
    b = bank(gamma=0.9)
    b.write(np.zeros(2), np.ones(3))
    for _ in range(5):
        b.fade()
    assert b.strength[0] == pytest.approx(0.9**5)


def test_a_faded_memory_is_deleted_and_the_rest_stay_whole():
    b = bank(gamma=0.5, s_min=0.2)
    b.write(np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    b.fade(), b.fade()  # 0.25
    b.write(np.array([0.0, 1.0]), np.array([0.0, 2.0, 0.0]))
    b.fade()  # 0.125 and 0.5
    assert len(b) == 1
    assert np.allclose(b.read(np.array([0.0, 1.0])), [0, 1, 0])  # value 2 at strength 0.5


def test_a_full_bank_replaces_its_weakest_memory():
    b = bank(capacity=2, gamma=0.9)
    b.write(np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    b.fade()
    b.write(np.array([0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    b.write(np.array([5.0, 5.0]), np.array([0.0, 0.0, 1.0]))
    assert len(b) == 2
    assert np.allclose(b.read(np.array([5.0, 5.0])), [0, 0, 1], atol=1e-6)
    assert b.read(np.array([1.0, 0.0]))[0] == 0  # the older, weaker one has gone


def test_memories_are_copies():
    b, key, value = bank(), np.ones(2), np.ones(3)
    b.write(key, value)
    key[:], value[:] = 7, 7
    assert np.allclose(b.read(np.ones(2)), 1)
