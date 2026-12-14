"""A counting model of what symbol comes next, smoothed over context depths."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.counts import CountModel
from basic_units.units.symbols import Symbolizer
from basic_units.world.probes import motifs


def lamp_model(n=1, depth=3, **kw):
    return CountModel(n, Symbolizer(retina=None, lamps=slice(0, n), bins=3), depth=depth, **kw)


def test_next_symbol_chances_sum_to_one():
    m = lamp_model()
    for x in [0, 1, 0.5, 0, 1, 0, 0, 1]:
        m.step(np.array([float(x)]))
        assert sum(m.chances().values()) == pytest.approx(1.0)


def test_a_repeated_cycle_is_predicted_surely_after_a_few_rounds():
    m = lamp_model()
    seq = [0.0, 1.0, 0.5] * 10
    out = [m.step(np.array([x])) for x in seq]
    assert out[-2].mean[0] == pytest.approx(seq[-1], abs=0.05)
    assert out[-2].var[0] < 0.01


def test_a_longer_context_wins_where_a_short_one_is_ambiguous():
    # after 0 comes 1 or 0.5, depending on the symbol before it
    seq = [1.0, 0.0, 1.0, 0.5, 0.0, 0.5] * 20
    m = lamp_model(depth=2)
    out = [m.step(np.array([x])) for x in seq]
    errors = [(out[t].mean[0] - seq[t + 1]) ** 2 for t in range(60, len(seq) - 1)]
    assert np.mean(errors) < 0.01


def test_an_unseen_context_backs_off_to_shorter_ones():
    m = lamp_model(depth=3)
    for x in [0.0, 1.0] * 20:
        m.step(np.array([x]))
    for x in [0.5, 0.5, 0.0]:  # a context of depth 3 never seen, but "0" was
        p = m.step(np.array([x]))
    assert p.mean[0] > 0.5  # 0 has always been followed by 1


def test_motif_steps_after_the_first_are_predicted_from_an_early_occurrence():
    w = motifs(6000, seed=0)
    m = CountModel(3, Symbolizer(retina=None, lamps=slice(0, 3), bins=5), depth=4)
    preds = np.stack([m.step(o).mean for o in w.obs])
    err = ((preds[:-1] - w.obs[1:]) ** 2).sum(1)
    # rows t whose next step is inside a motif, past its first step, from the 3rd occurrence on
    inside = (w.step[1:] >= 1) & (w.occurrence[1:] >= 2)
    assert inside.sum() > 50
    assert err[inside].mean() < 0.05


def test_its_cost_grows_with_the_symbols_it_has_seen():
    from basic_units.units.counts import CountModel
    from basic_units.units.symbols import Symbolizer

    model = CountModel(2, Symbolizer(None, slice(0, 2), bins=5), depth=2)
    model.step(np.array([0.0, 0.0]))
    model.step(np.array([1.0, 1.0]))
    before = model.cost
    for x in np.linspace(0, 1, 5):
        model.step(np.array([x, 1 - x]))
    assert model.cost > before
