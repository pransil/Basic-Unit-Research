"""Metrics on hand-made streams, where every answer can be worked out by hand, and the baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from basic_units import eval as ev
from basic_units.utils.config import load_config
from basic_units.world.generator import Stream, generate
from basic_units.world.motifs import BLINK, IDLE, KICK, PULSE

WORLD = load_config(Path(__file__).parents[1] / "configs" / "base.yaml")["world"]


def hand_stream(motif, step, variant=None, direction=None, obs=None):
    """A stream with 2 retina channels, 3 lamps and 1 noise channel, zero unless given."""
    n = len(motif)
    motif, step = np.array(motif), np.array(step)
    return Stream(
        obs=np.zeros((n, 6), np.float32) if obs is None else np.asarray(obs, np.float32),
        oracle=np.zeros((n, 6), np.float32),
        layer0=np.zeros((n, 6), np.float32),
        cell=np.zeros(n, int),
        direction=np.ones(n, int) if direction is None else np.array(direction),
        context=np.zeros(n, int),
        motif=motif,
        variant=np.where(motif == IDLE, -1, 0) if variant is None else np.array(variant),
        step=step,
        groups={"retina": slice(0, 2), "lamps": slice(2, 5), "noise": slice(5, 6)},
        split={BLINK: 2, KICK: 1, PULSE: 3},
    )


# ---------------------------------------------------------------- errors, windows, layers


def test_errors_compare_row_t_with_the_next_observation():
    obs = np.arange(12, dtype=np.float32).reshape(2, 6)
    s = hand_stream([IDLE, IDLE], [-1, -1], obs=obs)
    predicted = np.zeros((2, 6), np.float32)
    e = ev.errors(predicted, s)
    assert list(e) == ["retina", "lamp0", "lamp1", "lamp2", "noise"]
    assert e["retina"].tolist() == [(6**2 + 7**2) / 2]  # mean over the group's channels
    assert [e[k].tolist() for k in ("lamp0", "lamp1", "lamp2", "noise")] == [
        [64],
        [81],
        [100],
        [121],
    ]


def test_errors_can_be_taken_over_a_range_of_rows():
    s = generate({**WORLD, "steps": 100}, seed=0)
    whole, part = ev.errors(s.oracle, s), ev.errors(s.oracle, s, 20, 50)
    assert len(whole["retina"]) == 99 and len(part["retina"]) == 30
    assert all(np.array_equal(whole[k][20:50], part[k]) for k in whole)


def test_rows_split_into_between_onset_and_inside():
    """Row t predicts step t+1. Inside = the motif has already opened, so nothing is left to chance."""
    s = hand_stream([IDLE, IDLE, BLINK, BLINK, BLINK, IDLE], [-1, -1, 0, 1, 2, -1])
    layers = ev.layers(s)
    assert layers["between"].tolist() == [True, False, False, False, False]
    assert layers["onset"].tolist() == [False, True, False, False, False]
    assert layers["inside"].tolist() == [False, False, True, True, True]


# ---------------------------------------------------------------- occurrences


def test_occurrences_are_counted_per_situation():
    # blink v0, blink v1, blink v0 again: the third is the second time that v0 is seen
    motif = [IDLE, BLINK, BLINK, IDLE, BLINK, BLINK, IDLE, BLINK, BLINK, IDLE]
    step = [-1, 0, 1, -1, 0, 1, -1, 0, 1, -1]
    variant = [-1, 0, 0, -1, 1, 1, -1, 0, 0, -1]
    found = ev.occurrences(hand_stream(motif, step, variant))
    assert [(o.motif, o.variant, o.start, o.length, o.nth) for o in found] == [
        ("blink", 0, 1, 2, 1),
        ("blink", 1, 4, 2, 1),
        ("blink", 0, 7, 2, 2),
    ]


def test_kicks_from_the_two_sides_are_different_situations():
    """A weak kick moving left shows different retina cells from a weak kick moving right."""
    motif = [IDLE, KICK, KICK, IDLE, KICK, KICK, IDLE]
    found = ev.occurrences(
        hand_stream(motif, [-1, 0, 1, -1, 0, 1, -1], direction=[1, -1, -1, 1, 1, 1, 1])
    )
    assert [o.nth for o in found] == [1, 1]


def test_an_occurrence_cut_off_by_the_end_of_the_stream_is_dropped():
    assert ev.occurrences(hand_stream([IDLE, BLINK, BLINK], [-1, 0, 1])) == []


def test_occurrence_error_uses_only_the_predictable_rows_on_the_motifs_channels():
    # rows 1..3 are inside the blink that starts at step 1; row 0 is its (unpredictable) onset
    s = hand_stream([IDLE, BLINK, BLINK, BLINK, IDLE], [-1, 0, 1, 2, -1])
    e = {"lamp0": np.array([50.0, 1.0, 2.0, 6.0]), "retina": np.full(4, 9.0)}
    (o,) = ev.occurrences(s)
    assert ev.occurrence_error(o, e) == 3.0
    assert ev.split_error(o, e, s.split) == 2.0  # row 2 predicts step 2, where variants part


def test_split_step_is_where_the_variants_first_differ():
    assert generate({**WORLD, "steps": 50}, 0).split == {BLINK: 2, KICK: 1, PULSE: 3}


# ---------------------------------------------------------------- the summary


def test_summary_scores_the_oracle_1_and_persistence_0():
    s = generate({**WORLD, "steps": 20_000}, seed=0)
    oracle, persistence = ev.summary(s.oracle, s), ev.summary(s.obs, s)
    for group in ("retina", "lamps"):
        assert oracle[f"ratio/{group}"] == pytest.approx(1)
        assert oracle[f"skill/{group}"] == pytest.approx(1)
        assert persistence[f"skill/{group}"] == pytest.approx(0)
        assert persistence[f"ratio/{group}"] > 2
    layer0 = ev.summary(s.layer0, s)
    for motif in ("blink", "kick", "pulse"):
        assert oracle[f"motif/{motif}"] == 1  # every predictable step predicted
        assert layer0[f"motif/{motif}"] == 0  # the motif ignored
        assert oracle[f"split/{motif}"] == 1 and layer0[f"split/{motif}"] == 0
        assert oracle[f"nth/{motif}/2"] == 1 and layer0[f"nth/{motif}/2"] == 0
    assert oracle["motif/one_off"] == 1 and "split/one_off" not in oracle


def test_late_scores_cover_only_the_second_half():
    s = generate({**WORLD, "steps": 20_000}, seed=0)
    predicted = s.oracle.copy()
    predicted[:10_000] = 5.0  # hopeless at first, then perfect
    scores = ev.summary(predicted, s)
    assert scores["skill/retina"] < 0 and scores["late/skill/retina"] == pytest.approx(1)
    assert scores["motif/kick"] < 0 and scores["late/motif/kick"] == 1


# ---------------------------------------------------------------- lives of memories


def test_memories_are_sorted_by_what_was_happening_when_they_were_written():
    s = hand_stream(
        [IDLE, IDLE, BLINK, BLINK, IDLE, KICK, KICK, IDLE], [-1, -1, 0, 1, -1, 0, 1, -1]
    )
    lives = [(1, 4), (2, 5), (3, 9), (4, None), (5, 6), (6, 7)]
    kinds = ev.memory_kinds(lives, s)
    # step 4 ends the blink, so a memory written there is still about the blink
    assert kinds == ["nothing", "onset", "blink", "blink", "onset", "kick"]


def test_lifetimes_count_a_surviving_memory_up_to_the_end():
    s = hand_stream(
        [IDLE, BLINK, BLINK, BLINK, IDLE, IDLE, IDLE, IDLE], [-1, 0, 1, 2, -1, -1, -1, -1]
    )
    out = ev.memory_summary([(2, 4), (3, None), (6, 7)], s)
    assert out["memory/blink/written"] == 2 and out["memory/blink/mean_life"] == (2 + 5) / 2
    assert out["memory/blink/alive"] == 1
    assert out["memory/nothing/written"] == 1 and out["memory/nothing/alive"] == 0


# ---------------------------------------------------------------- baselines


def test_persistence_predicts_what_it_just_saw():
    m = ev.Persistence()
    assert m.step(np.array([1.0, 2.0])).tolist() == [1.0, 2.0]


def test_linear_ar_equals_ridge_regression_on_the_past():
    """The recursive solution must match solving the whole ridge problem from scratch."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    m = ev.LinearAR(n_obs=3, order=3, ridge=0.5)
    for row in x:
        predicted = m.step(row)
    past = np.vstack([np.zeros((2, 3)), x])  # before the first observation there are zeros
    feats = np.array([np.r_[past[t + 2], past[t + 1], past[t], 1.0] for t in range(60)])
    a, b = feats[:-1], x[1:]
    w = np.linalg.solve(a.T @ a + 0.5 * np.eye(10), a.T @ b)
    assert np.allclose(predicted, feats[-1] @ w, atol=1e-8)


def test_linear_ar_learns_a_linear_rule_and_beats_persistence():
    t = np.arange(400)
    x = np.stack([np.sin(0.3 * t), np.cos(0.3 * t)], 1)
    m = ev.LinearAR(n_obs=2, order=2, ridge=1e-3)
    predicted = np.array([m.step(row) for row in x])
    assert ((predicted[200:-1] - x[201:]) ** 2).mean() < 1e-6
