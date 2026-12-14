"""The shared prediction contract, the symbolizer and the lookup table on symbols."""

from __future__ import annotations

import math

import numpy as np
import pytest

from basic_units.units.lookup import LookupTable
from basic_units.units.predict import VAR_FLOOR, Prediction, gaussian_bits
from basic_units.units.symbols import Symbolizer
from basic_units.world.probes import ball


def test_gaussian_bits_match_the_formula_and_sum_over_channels():
    y, m, v = np.array([1.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 4.0])
    nats = 0.5 * np.log(2 * np.pi * v) + (y - m) ** 2 / (2 * v)
    assert gaussian_bits(y, Prediction(m, v)) == pytest.approx(nats.sum() / math.log(2))


def test_gaussian_bits_floor_the_variance():
    p = Prediction(np.zeros(1), np.zeros(1))
    assert np.isfinite(gaussian_bits(np.zeros(1), p))
    assert gaussian_bits(np.zeros(1), p) == pytest.approx(
        gaussian_bits(np.zeros(1), Prediction(np.zeros(1), np.full(1, VAR_FLOOR)))
    )


def test_the_symbolizer_finds_the_ball_and_bins_lamps_without_ground_truth():
    s = Symbolizer(retina=slice(0, 4), lamps=slice(4, 5), bins=5)
    s(np.array([0, 0, 0, 0, 0.0]))
    s(np.array([0, 0, 0, 0, 1.0]))  # lamp range now 0 to 1
    assert s(np.array([0.1, 0.9, 0.2, 0, 0.5])) == (1, 2)
    assert s(np.array([0, 0, 0, 1, 0.75])) == (3, 3)


def test_the_symbolizer_gives_bin_0_before_it_has_seen_a_range():
    s = Symbolizer(retina=None, lamps=slice(0, 2), bins=5)
    assert s(np.array([0.3, 7.0])) == (0, 0)


def test_lookup_predicts_exactly_after_one_example_of_a_deterministic_context():
    t = LookupTable(1, Symbolizer(retina=None, lamps=slice(0, 1), bins=3), history=1)
    seq = [0.0, 1.0, 0.5] * 4
    preds = [t.step(np.array([x])) for x in seq]
    # third cycle on: every context has been followed once already
    for i in range(6, len(seq) - 1):
        assert preds[i].mean[0] == pytest.approx(seq[i + 1])


def test_lookup_variance_falls_with_count_in_a_deterministic_context():
    t = LookupTable(1, Symbolizer(retina=None, lamps=slice(0, 1), bins=3), history=1)
    variances = []
    for x in [0.0, 1.0] * 30:
        p = t.step(np.array([x]))
        variances.append(p.var[0])
    assert variances[-1] < variances[5] / 5
    assert min(variances) >= VAR_FLOOR


def test_lookup_variance_matches_the_noise_of_a_noisy_context():
    rng = np.random.default_rng(0)
    t = LookupTable(1, Symbolizer(retina=None, lamps=None), history=1)  # one context only
    for x in rng.normal(3.0, 0.5, 4000):
        p = t.step(np.array([x]))
    assert p.mean[0] == pytest.approx(3.0, abs=0.05)
    assert p.var[0] == pytest.approx(0.25, rel=0.1)


def test_an_unseen_context_falls_back_to_the_overall_mean_with_a_wide_variance():
    t = LookupTable(1, Symbolizer(retina=None, lamps=slice(0, 1), bins=3), history=1)
    for x in [0.0, 1.0] * 10:
        t.step(np.array([x]))
    p = t.step(np.array([0.5]))  # a new symbol
    assert p.mean[0] == pytest.approx(0.5, abs=0.1)
    assert t.last_count == 0 and p.var[0] > 0.1


def test_lookup_is_near_exact_on_the_ball_after_a_few_bounces():
    w = ball(steps=600, seed=0)
    retina = w.groups["retina"]
    t = LookupTable(retina.stop, Symbolizer(retina=retina, lamps=None), history=2)
    preds = np.stack([t.step(o[retina]).mean for o in w.obs])
    late = (preds[300:-1] - w.obs[301:, retina]) ** 2
    assert late.mean() < 1e-6


def test_a_channel_of_pure_noise_is_predicted_by_its_overall_mean_in_every_context():
    rng = np.random.default_rng(5)
    steps = 3000
    key = rng.integers(0, 3, steps) / 2  # 3 symbols, no rule
    noise = rng.normal(0, 1, steps)
    t = LookupTable(2, Symbolizer(retina=None, lamps=slice(0, 1), bins=3), history=2)
    preds = np.stack([t.step(np.array([k, x])).mean for k, x in zip(key, noise, strict=True)])
    late = preds[1500:-1, 1]
    assert np.abs(late).max() < 0.15  # a context's own mean of ~300 draws would stray to ~0.2
    err = ((late - noise[1501:]) ** 2).mean()
    assert err < 1.02
