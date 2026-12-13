"""The rule-driven world: layers 0 to 2, noise, ground truth and the oracle (SPEC §3)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from basic_units.utils.config import load_config
from basic_units.world.generator import generate
from basic_units.world.motifs import BLINK, IDLE, KICK, ONE_OFF, PULSE, Rules

WORLD = load_config(Path(__file__).parents[1] / "configs" / "base.yaml")["world"]
SIGNAL = slice(0, 19)  # retina and lamps: every channel that follows a rule
BLINK_LAMP, PULSE_LAMP, CONTEXT_LAMP = 16, 17, 18


def world(**changes):
    """The base world with some settings changed, e.g. steps=500 or motifs__kick__mean_gap=None."""
    cfg = copy.deepcopy(WORLD)
    for key, value in changes.items():
        node = cfg
        *parents, leaf = key.split("__")
        for p in parents:
            node = node[p]
        assert leaf in node, key
        node[leaf] = value
    return cfg


LAYER_0 = {
    "context_hold": None,
    "motifs__blink__mean_gap": None,
    "motifs__kick__mean_gap": None,
    "motifs__pulse__mean_gap": None,
    "motifs__one_off__window": None,
}


@pytest.fixture(scope="module")
def streams():
    """Four full-length streams, for everything that counts rare events."""
    return [generate(WORLD, seed) for seed in range(4)]


def onsets(s, motif):
    return np.flatnonzero((s.motif == motif) & (s.step == 0))


def all_states(rules):
    """Every state reachable from the start, the one-off included."""
    todo, seen = list(rules.orbit), set(rules.orbit)
    while todo:
        state = todo.pop()
        found = [n for _, n in rules.next_states(state)]
        if state.motif == IDLE:
            found.append(rules.start_one_off(state))
        for n in found:
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return seen


# ---------------------------------------------------------------- determinism and shapes


def test_same_seed_gives_an_identical_stream_whatever_the_global_rng():
    np.random.seed(0)
    a = generate(world(steps=2000), seed=5)
    np.random.seed(1)
    b = generate(world(steps=2000), seed=5)
    for name in ("obs", "oracle", "cell", "direction", "context", "motif", "variant", "step"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_different_seeds_differ_in_events_and_noise():
    a, b = generate(world(steps=2000), seed=5), generate(world(steps=2000), seed=6)
    assert not np.array_equal(a.motif, b.motif)
    assert not np.array_equal(a.obs[:, a.groups["noise"]], b.obs[:, b.groups["noise"]])


def test_shapes_types_and_channel_groups():
    s = generate(world(steps=300), seed=0)
    assert s.obs.shape == s.oracle.shape == (300, 27)
    assert s.obs.dtype == s.oracle.dtype == np.float32
    assert s.groups == {"retina": slice(0, 16), "lamps": slice(16, 19), "noise": slice(19, 27)}
    assert all(len(x) == 300 for x in (s.cell, s.direction, s.context, s.motif, s.variant, s.step))


# ---------------------------------------------------------------- layer 0: the ball


def test_ball_alone_is_a_bounce_with_period_30():
    s = generate(world(steps=200, **LAYER_0), seed=3)
    up_and_down = list(range(16)) + list(range(14, 0, -1))
    start = next(
        i for i in range(30) if all(up_and_down[(i + t) % 30] == s.cell[t] for t in range(30))
    )
    assert [up_and_down[(start + t) % 30] for t in range(200)] == s.cell.tolist()
    assert (s.motif == IDLE).all() and (s.obs[:, s.groups["lamps"]] == 0).all()


def test_ball_stays_on_the_track_and_only_a_kick_moves_it_oddly(streams):
    for s in streams:
        assert s.cell.min() == 0 and s.cell.max() == 15
        moved = np.diff(s.cell)
        kicked = s.motif[1:] == KICK
        assert (np.abs(moved[~kicked]) == 1).all()
        turned = np.flatnonzero((s.direction[1:] != s.direction[:-1]) & ~kicked)
        assert set(s.cell[turned].tolist()) == {0, 15}  # otherwise it turns only at the walls


def test_retina_is_a_bump_of_the_spec_width_on_the_ball(streams):
    s = streams[0]
    assert (s.obs[:, s.groups["retina"]].argmax(1) == s.cell).all()
    row = s.obs[np.flatnonzero(s.cell == 8)[0], :16]
    assert row[8] == 1 and row[7] == row[9] == pytest.approx(np.exp(-1 / (2 * 0.7**2)))


# ---------------------------------------------------------------- layer 1: motifs


@pytest.mark.parametrize(
    "motif, gap, tol", [(BLINK, 40, 0.05), (KICK, 150, 0.1), (PULSE, 600, 0.2)]
)
def test_onset_rates_match_the_config(streams, motif, gap, tol):
    n = sum(len(onsets(s, motif)) for s in streams)
    assert sum(len(s.obs) for s in streams) / n == pytest.approx(gap, rel=tol)


def test_onset_rate_follows_a_changed_config():
    s = generate(world(motifs__blink__mean_gap=20), seed=0)
    assert len(s.obs) / len(onsets(s, BLINK)) == pytest.approx(20, rel=0.08)


@pytest.mark.parametrize(
    "motif, lamp, patterns",
    [
        (BLINK, BLINK_LAMP, [[1, 0, 1], [1, 0, 0, 1]]),
        (PULSE, PULSE_LAMP, [[0.25, 0.5, 0.75, 0], [0.25, 0.5, 0.75, 1, 0]]),
    ],
)
def test_lamp_motifs_show_their_pattern_then_go_dark(streams, motif, lamp, patterns):
    s = streams[0]
    seen = set()
    for t in onsets(s, motif)[:-1]:
        v = int(s.variant[t])
        n = len(patterns[v])
        assert s.obs[t : t + n, lamp].tolist() == patterns[v]
        assert (s.motif[t : t + n] == motif).all() and s.step[t : t + n].tolist() == list(range(n))
        assert s.motif[t + n] == IDLE and s.obs[t + n, lamp] == 0
        seen.add(v)
    assert seen == {0, 1}
    other = s.motif != motif
    assert (s.obs[other & (s.motif != ONE_OFF), lamp] == 0).all()


def test_kick_reverses_one_cell_then_jumps(streams):
    # (cell, direction) just before -> the next two cells, worked out by hand
    expected = {(6, 1): [5, 3], (6, -1): [7, 9], (9, 1): [8, 4], (9, -1): [10, 14]}
    seen = set()
    for s in streams:
        for t in onsets(s, KICK)[:-1]:
            before = (int(s.cell[t - 1]), int(s.direction[t - 1]))
            assert s.cell[t : t + 2].tolist() == expected[before]
            assert s.direction[t] == s.direction[t + 1] == -before[1]
            assert s.motif[t + 2] == IDLE
            seen.add(before)
    assert seen == set(expected)


def test_one_off_appears_once_and_its_opening_appears_nowhere_else(streams):
    for s in streams:
        (t,) = onsets(s, ONE_OFF)
        assert 0.2 * len(s.obs) <= t <= 0.5 * len(s.obs) + 10
        assert s.obs[t : t + 3, 16:18].tolist() == [[1, 1], [0, 1], [1, 0]]
        both_lit = np.flatnonzero((s.obs[:, BLINK_LAMP] > 0) & (s.obs[:, PULSE_LAMP] > 0))
        assert both_lit.tolist() == [t]
    assert len({int(onsets(s, ONE_OFF)[0]) for s in streams}) == 4  # the time is random


# ---------------------------------------------------------------- layer 2: variants and cues


def test_variant_follows_the_cue_on_the_step_before_onset(streams):
    for s in streams:
        t = onsets(s, BLINK)
        assert (s.variant[t] == s.context[t - 1]).all()
        t = onsets(s, KICK)
        assert (s.variant[t] == np.where(s.cell[t - 1] == 6, 0, 1)).all()
        assert set(s.cell[t - 1].tolist()) == {6, 9}
        t = onsets(s, PULSE)
        assert (s.variant[t] == (s.direction[t - 1] > 0)).all()


def test_variants_open_identically_so_only_the_cue_tells_them_apart(streams):
    """Lamp motifs: same first value. Kick: the first step is a plain one-cell reversal."""
    s = streams[0]
    for motif, lamp in ((BLINK, BLINK_LAMP), (PULSE, PULSE_LAMP)):
        assert len(set(s.obs[onsets(s, motif), lamp].tolist())) == 1
    t = onsets(s, KICK)
    assert (s.cell[t] - s.cell[t - 1] == -s.direction[t - 1]).all()


def test_context_lamp_holds_about_200_steps_and_never_flips_in_a_motif(streams):
    flips = 0
    for s in streams:
        assert (s.obs[:, CONTEXT_LAMP] == s.context).all()
        at = np.flatnonzero(np.diff(s.context)) + 1
        assert (s.motif[at] == IDLE).all() and (s.motif[at - 1] == IDLE).all()
        flips += len(at)
    assert sum(len(s.obs) for s in streams) / flips == pytest.approx(200, rel=0.1)


# ---------------------------------------------------------------- noise


def test_noise_is_standard_normal_and_leaves_the_events_alone(streams):
    s = streams[0]
    noise = s.obs[:, s.groups["noise"]]
    assert abs(noise.mean()) < 0.01 and noise.std() == pytest.approx(1, abs=0.01)
    few = generate(world(n_noise=2), seed=0)
    assert few.obs.shape[1] == 21
    assert np.array_equal(few.obs[:, SIGNAL], s.obs[:, SIGNAL])


# ---------------------------------------------------------------- the oracle


def test_next_state_probabilities_are_a_distribution_for_every_state():
    rules = Rules(WORLD)
    states = all_states(rules)
    assert {s.motif for s in states} == {IDLE, BLINK, KICK, PULSE, ONE_OFF}
    for state in states:
        p = [q for q, _ in rules.next_states(state)]
        assert min(p) >= 0 and sum(p) == pytest.approx(1, abs=1e-12)


def test_oracle_beats_persistence_on_every_channel_group(streams):
    for s in streams:
        for name, group in s.groups.items():
            target = s.obs[1:, group]
            oracle = ((s.oracle[:-1, group] - target) ** 2).mean()
            persistence = ((s.obs[:-1, group] - target) ** 2).mean()
            assert 0 < oracle < persistence, name


def test_oracle_is_exact_inside_a_motif(streams):
    """Once a motif has opened, history and cue fix the rest, up to the step that ends it."""
    for s in streams:
        inside = s.motif[:-1] != IDLE  # row t predicts step t + 1
        assert np.array_equal(s.oracle[:-1][inside][:, SIGNAL], s.obs[1:][inside][:, SIGNAL])


def test_oracle_matches_the_average_of_what_actually_followed(streams):
    cell, direction, idle, oracle, after = (
        np.concatenate(x)
        for x in zip(
            *(
                (s.cell[:-1], s.direction[:-1], s.motif[:-1] == IDLE, s.oracle[:-1], s.obs[1:])
                for s in streams
            ),
            strict=True,
        )
    )
    # all idle steps together pin the lamps: the standard error is about 0.0004
    gap = (oracle[idle] - after[idle]).mean(0)
    assert np.abs(gap[16:18]).max() < 0.002
    # the steps where a kick can start pin the retina: about 0.003 for a 0.06 chance of a kick
    for c, d in [(6, 1), (6, -1), (9, 1), (9, -1)]:
        here = idle & (cell == c) & (direction == d)
        assert np.abs((oracle[here] - after[here]).mean(0)[:16]).max() < 0.015
        assert oracle[here][:, c - d].min() > 0.04  # it does allow for the kick


def test_layer0_prediction_knows_the_ball_but_no_motif(streams):
    s = streams[0]
    assert (s.layer0[:, 16:18] == 0).all()  # never expects a blink or a pulse
    assert np.array_equal(s.layer0[:, CONTEXT_LAMP], s.obs[:, CONTEXT_LAMP])
    target, predicted = s.obs[1:, :16], s.layer0[:-1, :16]
    kicked = s.motif[1:] == KICK
    assert np.array_equal(predicted[~kicked], target[~kicked])
    assert (predicted[kicked].argmax(1) != target[kicked].argmax(1)).all()


# ---------------------------------------------------------------- settings that cannot work


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"motifs__blink__patterns": [[1, 0, 1], [0, 1, 1]]}, "blink.*start the same"),
        ({"motifs__pulse__patterns": [[0.5, 0], [0.5, 0]]}, "pulse.*differ"),
        ({"motifs__blink__patterns": [[1, 0, 1]]}, "blink.*two"),
        ({"motifs__kick__jumps": [2, 2]}, "kick.*differ"),
        ({"motifs__kick__jumps": [2, 7]}, "kick.*track"),
        ({"motifs__one_off__pattern": [[1, 0], [1, 1]]}, "one_off.*both lamps"),
        ({"n_lamps": 2}, "n_lamps"),
        ({"motifs__blink__mean_gap": 3}, "mean_gap"),
    ],
)
def test_a_world_that_cannot_work_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        generate(world(steps=100, **changes), seed=0)


# ---------------------------------------------------------------- motifs that arrive late


def test_a_late_motif_never_starts_early_and_then_keeps_its_rate():
    s = generate(world(motifs__kick__start=20000), 0)
    kicks = onsets(s, KICK)
    assert kicks.min() >= 20000 and kicks.min() < 22000
    assert np.diff(kicks).mean() == pytest.approx(150, rel=0.2)
    assert onsets(s, BLINK).min() < 1000  # the others do not wait


def test_the_oracle_expects_a_late_motif_from_its_first_possible_step_on():
    s = generate(world(motifs__pulse__start=300, steps=600, motifs__one_off__window=None), 0)
    idle = s.motif == IDLE
    expected = s.oracle[:, PULSE_LAMP]  # row t is about step t + 1
    assert (expected[:299][idle[:299]] == 0).all() and (expected[299:][idle[299:]] > 0).all()


def test_start_at_zero_is_the_same_as_always():
    late, always = (generate(world(steps=2000, motifs__kick__start=x), 3) for x in (0, 1))
    assert np.array_equal(late.obs, always.obs)  # no state can begin at step 0 anyway


@pytest.mark.parametrize("start", [-1, 2.5, None])
def test_a_start_that_is_not_a_step_is_refused(start):
    with pytest.raises(ValueError, match="start"):
        generate(world(steps=50, motifs__kick__start=start), 0)
