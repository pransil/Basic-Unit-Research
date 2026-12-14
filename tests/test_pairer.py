"""The cue-effect pairer: finds which channel's flash announces which other channel's, and when."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units.units.pairer import Pairer
from basic_units.world.probes import delays


def test_evidence_starts_at_zero_and_no_channel_pairs_with_itself():
    p = Pairer(3)
    assert (np.nan_to_num(p.evidence) == 0).all()
    for o in np.eye(3)[[0, 1, 2, 0, 1, 2] * 20]:
        p.step(o)
    assert np.isnan(np.diag(p.evidence)).all()


def test_chances_are_probabilities():
    w = delays(3000, [30.0], seed=0, distractors=1)
    p = Pairer(3)
    for o in w.obs:
        out = p.step(o)
        assert ((out.mean >= 0) & (out.mean <= 1)).all()
        assert (out.var > 0).all()


def test_it_finds_a_true_pair_among_distractors():
    w = delays(6000, [30.0], seed=1, distractors=2)
    p = Pairer(4)
    for o in w.obs:
        p.step(o)
    assert (0, 1) in p.pairs()
    assert not any(c >= 2 or e >= 2 for c, e in p.pairs())


@pytest.mark.slow
def test_it_finds_two_true_pairs_among_distractors():
    w = delays(30000, [30.0, 100.0], seed=1, distractors=2)
    p = Pairer(6)
    for o in w.obs:
        p.step(o)
    found = p.pairs()
    assert (0, 1) in found and (2, 3) in found
    assert not any(c >= 4 or e >= 4 for c, e in found)  # the distractors pair with nothing


def test_channels_with_no_rule_give_no_pair():
    w = delays(6000, [30.0], seed=2, distractors=3)
    p = Pairer(3, channels=[2, 3, 4])
    for o in w.obs:
        p.step(o)
    assert p.pairs() == []
