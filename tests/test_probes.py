"""Probe worlds: each has the rule it says, and the same seed gives the same world."""

from __future__ import annotations

import numpy as np

from basic_units.world.probes import ball, change, delays, motifs


def test_the_same_seed_gives_the_same_probe():
    assert np.array_equal(
        delays(2000, [30.0], 3, distractors=1).obs, delays(2000, [30.0], 3, distractors=1).obs
    )
    assert np.array_equal(change(500, 3).obs, change(500, 3).obs)
    assert np.array_equal(motifs(500, 3).obs, motifs(500, 3).obs)


def test_the_ball_probe_has_no_motifs_and_its_oracle_is_exact():
    w = ball(300, 0)
    assert (w.motif == -1).all()
    retina = w.groups["retina"]
    assert np.allclose(w.oracle[:-1, retina], w.obs[1:, retina], atol=1e-6)


def test_every_effect_follows_a_cue_and_omitted_ones_are_missing():
    w = delays(20000, [30.0], 0, omit=0.5)
    cues, effects = w.obs[:, 0].sum(), w.obs[:, 1].sum()
    assert 0.35 < effects / cues < 0.65


def test_the_change_level_is_constant_between_changes():
    w = change(3000, 1)
    steps = np.flatnonzero(np.diff(w.level)) + 1
    assert np.array_equal(steps, w.changes)


def test_the_motif_oracle_is_exact_inside_a_motif():
    w = motifs(3000, 0)
    inside = (w.step[:-1] >= 0) & (w.step[1:] >= 1)
    assert inside.sum() > 50
    assert np.allclose(w.oracle[:-1][inside], w.obs[1:][inside])
    assert set(np.unique(w.motif)) == {-1, 0, 1, 2}
