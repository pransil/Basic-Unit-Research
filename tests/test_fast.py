"""The fast unit: a bank of one-shot memories that fade."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.fast import FastUnit


def bank(**changes):
    settings = {"capacity": 4, "temp": 0.1, "s_min": 0.05, "decay": "fixed", "gamma": 0.9}
    settings |= {"beta": 0.9, "lam": 0.01, "min_share": 0.01, "silence": None}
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


# ---------------------------------------------------------------- credit decay


def test_credit_is_a_running_mean_of_the_gain_for_memories_that_took_part():
    b = bank(decay="credit", beta=0.9, temp=0.1)
    b.write(np.zeros(2), np.ones(3))
    b.write(np.full(2, 100.0), np.ones(3))  # far away: takes no part
    b.read(np.zeros(2))
    b.assign_credit(np.array([2.0, 2.0]))
    b.assign_credit(np.array([1.0, 1.0]))
    assert b.credit[:2] == pytest.approx([0.9 * 0.2 + 0.1, 0.0])


def test_strength_follows_the_credit_formula():
    b = bank(decay="credit", lam=0.05)
    b.write(np.zeros(2), np.ones(3))
    b.credit[0] = 1.5
    b.fade()
    assert b.strength[0] == pytest.approx(np.exp(-0.05 * np.log1p(np.exp(-1.5))))


def test_a_memory_that_always_helps_keeps_its_strength():
    b = bank(decay="credit", lam=0.01)
    b.write(np.zeros(2), np.ones(3))
    for _ in range(2000):
        b.read(np.zeros(2))
        b.assign_credit(np.array([20.0]))
        b.fade()
    assert b.strength[0] > 0.9  # a fixed decay of the same size would be at exp(-14)


def test_a_memory_that_never_helps_is_gone_when_the_formula_says():
    b = bank(decay="credit", lam=0.01, s_min=0.05)
    b.write(np.zeros(2), np.ones(3))
    expected = np.log(1 / 0.05) / (0.01 * np.log(2))  # credit stays 0, softplus(0) = ln 2
    steps = 0
    while len(b):
        b.fade()
        steps += 1
    assert steps == int(np.ceil(expected))


def test_a_harmful_memory_fades_faster_than_a_useless_one():
    b = bank(decay="credit", lam=0.01)
    b.write(np.zeros(2), np.ones(3)), b.write(np.zeros(2), np.ones(3))
    for _ in range(50):
        b.read(np.zeros(2))
        b.assign_credit(np.array([-5.0, 0.0]))
        b.fade()
    assert b.strength[0] < 0.5 * b.strength[1]


def test_leaving_one_out_equals_a_bank_that_never_had_it():
    rng = np.random.default_rng(0)
    keys, values = rng.normal(size=(4, 2)), rng.normal(size=(4, 3))
    strength, query = np.array([1.0, 0.7, 0.4, 0.2]), rng.normal(size=2)
    whole = bank(temp=1.5)
    for k, v in zip(keys, values, strict=True):
        whole.write(k, v)
    whole.strength[:4] = strength
    whole.read(query)
    for i, without in enumerate(whole.leave_one_out()):
        rest = [j for j in range(4) if j != i]
        smaller = bank(temp=1.5)
        for j in rest:
            smaller.write(keys[j], values[j])
        smaller.strength[:3] = strength[rest]
        assert np.allclose(without, smaller.read(query))


def test_leaving_out_the_only_memory_reads_zero():
    b = bank()
    b.write(np.zeros(2), np.ones(3))
    b.read(np.zeros(2))
    assert b.leave_one_out().tolist() == [[0, 0, 0]]


def test_credit_stays_with_its_memory_when_others_are_deleted():
    b = bank(decay="credit", lam=0.01)
    for _ in range(3):
        b.write(np.zeros(2), np.ones(3))
    b.credit[:3], b.strength[0] = [1, 2, 3], 0.01  # the first one is about to go
    b.fade()
    assert b.credit[:2].tolist() == [2, 3]


def test_replacement_starts_with_a_clean_record():
    b = bank(capacity=1, decay="credit")
    b.write(np.zeros(2), np.ones(3))
    b.credit[0] = 9
    b.write(np.ones(2), np.ones(3))
    assert b.credit[0] == 0


def test_lives_records_when_each_memory_was_written_and_lost():
    b = bank(capacity=2, gamma=0.5, s_min=0.3)
    b.write(np.zeros(2), np.ones(3))  # step 0
    b.fade()  # now step 1, strength 0.5
    b.write(np.ones(2), np.ones(3))  # step 1
    b.fade()  # now step 2: the first is at 0.25 and goes
    b.write(np.ones(2), np.ones(3))
    b.write(np.ones(2), np.ones(3))  # step 2, full: the one from step 1 is replaced
    assert b.lives() == [(0, 2), (1, 2), (2, None), (2, None)]


# ---------------------------------------------------------------- staying silent


def test_silence_competes_like_a_memory_at_that_distance_with_value_zero():
    b, with_zero = bank(temp=2.0, silence=3.0), bank(temp=2.0)
    for x in (b, with_zero):
        x.write(np.zeros(2), np.array([1.0, 2.0, 3.0]))
        x.write(np.array([1.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    query = np.array([0.5, 0.0])
    with_zero.write(query + [np.sqrt(3.0), 0], np.zeros(3))
    assert np.allclose(b.read(query), with_zero.read(query))


def test_a_bank_with_nothing_similar_says_nothing():
    b = bank(temp=0.1, silence=1.0)
    b.write(np.zeros(2), np.ones(3))
    assert np.allclose(b.read(np.full(2, 10.0)), 0, atol=1e-12)
    assert np.allclose(b.read(np.zeros(2)), 1, atol=1e-3)


def test_leaving_one_out_is_exact_with_silence_too():
    rng = np.random.default_rng(1)
    keys, values, query = rng.normal(size=(3, 2)), rng.normal(size=(3, 3)), rng.normal(size=2)
    whole = bank(temp=1.5, silence=1.0)
    for k, v in zip(keys, values, strict=True):
        whole.write(k, v)
    whole.read(query)
    for i, without in enumerate(whole.leave_one_out()):
        smaller = bank(temp=1.5, silence=1.0)
        for j in range(3):
            if j != i:
                smaller.write(keys[j], values[j])
        assert np.allclose(without, smaller.read(query))
