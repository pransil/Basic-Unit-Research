"""Channels whose balance between sequence and chance changes, with and without a signal."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from basic_units import eval as ev
from basic_units.utils.config import load_config
from basic_units.world.extra import LINEAR, MEAN
from basic_units.world.generator import generate
from basic_units.world.shift import SHIFTING, ideal_without_signal

WORLD = load_config(Path(__file__).parents[1] / "configs" / "base.yaml")["world"]
SHIFT = {"hold": 300, "shares": [0.05, 0.95], "lag": 40, "lag_spread": 0.1}


def world(steps=30000, extra=None, **shift):
    cfg = copy.deepcopy(WORLD)
    cfg["steps"] = steps
    cfg["extra"] |= {"shift": SHIFT | shift} | (extra or {})
    return cfg


def column(stream, name):
    return stream.obs[:, stream.groups[name].start]


def changes(stream, name):
    """Steps that are the first under a new balance."""
    return np.flatnonzero(np.diff(stream.needed[name])) + 2


def test_shift_is_off_by_default_and_leaves_everything_else_as_it_was():
    cfg = copy.deepcopy(WORLD) | {"steps": 3000}
    plain, more = generate(cfg, 3), generate(world(3000), 3)
    n = plain.obs.shape[1]
    assert more.obs.shape[1] == n + 5
    assert np.array_equal(plain.obs, more.obs[:, :n])


def test_the_sequence_leads_in_one_phase_and_chance_in_the_other():
    """What the oracle cannot foresee is the part that is chance."""
    stream = generate(world(), 0)
    for name in SHIFTING:
        c, needed = stream.groups[name].start, stream.needed[name][:-1]
        left = (stream.obs[1:, c] - stream.oracle[:-1, c]) ** 2
        assert left[needed == LINEAR].mean() == pytest.approx(0.05, rel=0.15)
        assert left[needed == MEAN].mean() == pytest.approx(0.95, rel=0.1)


def test_the_size_of_the_signal_does_not_give_the_phase_away():
    stream = generate(world(60000), 0)
    for name in SHIFTING:
        x, needed = column(stream, name)[1:], stream.needed[name][:-1]
        assert x[needed == LINEAR].var() == pytest.approx(x[needed == MEAN].var(), rel=0.12)


def test_phases_last_about_as_long_as_asked():
    gaps = np.diff(changes(generate(world(100000), 0), "shift_free"))
    assert gaps.mean() == pytest.approx(300, rel=0.2)
    assert gaps.std() > 150  # at random times: no rhythm to learn


def test_the_signal_now_comes_one_step_before_every_first_step_of_a_new_phase():
    """It can be seen when the first step of the new phase has to be predicted, and not before."""
    stream = generate(world(), 0)
    assert np.array_equal(
        np.flatnonzero(column(stream, "signal_now")) + 1, changes(stream, "shift_now")
    )


def test_the_signal_later_comes_about_the_lag_before_the_change():
    stream = generate(world(100000), 0)
    flashes, at = np.flatnonzero(column(stream, "signal_later")), changes(stream, "shift_later")
    lags = at - flashes[: len(at)]
    assert np.exp(np.log(lags).mean()) == pytest.approx(40, rel=0.05)
    assert np.log(lags).std() == pytest.approx(0.1, rel=0.2)


def test_no_signal_fits_the_free_channel():
    stream = generate(world(60000), 0)
    at = changes(stream, "shift_free")
    for signal in ("signal_now", "signal_later"):
        flashes = np.flatnonzero(column(stream, signal))
        assert len(np.intersect1d(at, flashes + 1)) <= 3


def test_the_ideal_observer_notices_a_change_within_a_few_steps():
    stream = generate(world(60000), 0)
    c = stream.groups["shift_free"].start
    x, oracle, needed = stream.obs[:, c], stream.oracle[:, c], stream.needed["shift_free"]
    ideal = ideal_without_signal(x, oracle, needed, SHIFT)
    above = (ideal[:-1] - stream.oracle[:-1, c]) ** 2
    at = [t for t in changes(stream, "shift_free") if t < 59900]
    first, later = (
        np.mean([above[t - 1 + a : t - 1 + b].mean() for t in at]) for a, b in ((0, 2), (20, 60))
    )
    assert first > 0.4 and later < 0.02


def test_the_summary_scores_the_shifting_channels():
    stream = generate(world(5000), 0)
    best = ev.summary(stream.oracle, stream)
    assert all(best[f"late/excess/{name}"] == pytest.approx(0) for name in SHIFTING)
