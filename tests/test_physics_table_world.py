"""Table world (MuJoCo), version 1.1: invariants, not golden numbers."""

import numpy as np
import pytest

from basic_units.physics import table_world as tw

STEPS = 3000


@pytest.fixture(scope="module")
def w():
    return tw.generate(seed=500, steps=STEPS)


def test_same_seed_same_stream(w):
    w2 = tw.generate(seed=500, steps=STEPS)
    for k in ("obs", "true_box", "push_t", "push_dv", "mass", "friction"):
        np.testing.assert_array_equal(w[k], w2[k])


def test_other_seed_other_parameters(w):
    w2 = tw.generate(seed=501, steps=200)
    assert not np.allclose(w["mass"], w2["mass"])


def test_parameters_in_their_ranges(w):
    assert ((w["mass"] >= 0.12) & (w["mass"] <= 0.3)).all()
    assert ((w["friction"] >= 0.05) & (w["friction"] <= 0.3)).all()


def test_boxes_stay_inside_the_walls(w):
    # inner wall face at HALF - 0.02 = 0.48; a box centre cannot pass 0.48 - BOX = 0.45 (+ contact softness)
    assert np.abs(w["true_box"][:, :, :2]).max() <= tw.HALF - 0.02 - tw.BOX + 2e-3


def test_push_gives_the_fixed_impulse(w):
    assert len(w["push_t"]) > 0
    j = np.linalg.norm(w["push_dv"], axis=1) * w["mass"][w["push_box"]]
    np.testing.assert_allclose(j, tw.IMPULSE, rtol=1e-6)


def test_push_shows_in_the_row_of_its_step(w):
    # obs[t] is the state after step t, and the push acts on step t: the velocity jumps between t-1 and t
    tb = w["true_box"]
    for t, i, dv in zip(w["push_t"], w["push_box"], w["push_dv"], strict=True):
        jump = tb[t, i, 2:] - tb[t - 1, i, 2:]
        assert np.dot(jump, dv) > 0.5 * np.dot(dv, dv)


def test_sliding_decelerates_at_mu_g(w):
    tb, ratios = w["true_box"], []
    for t, i in zip(w["push_t"], w["push_box"], strict=True):
        if t + 15 >= len(tb):
            continue
        sp = np.linalg.norm(tb[t + 2 : t + 15, i, 2:], axis=1)
        if (sp > 0.05).all():
            slope = -np.polyfit(np.arange(len(sp)) * tw.DT, sp, 1)[0]
            ratios.append(slope / (w["friction"][i] * 9.81))
    assert len(ratios) >= 3
    assert abs(np.median(ratios) - 1) < 0.05


def test_occluded_values_are_nan_and_seen_matches(w):
    x = w["true_box"][:, :, 0]
    hidden = (x > tw.OCCLUDER[0]) & (x < tw.OCCLUDER[1])
    box_obs = w["obs"][:, : 4 * len(w["mass"])].reshape(len(x), -1, 4)
    assert np.isnan(box_obs[hidden]).all()
    assert not np.isnan(box_obs[~hidden]).any()
    np.testing.assert_array_equal(w["seen"], ~np.isnan(w["obs"]))


def test_heralded_pushes_follow_a_herald(w):
    for t, her in zip(w["push_t"], w["push_heralded"], strict=True):
        if her:
            assert (w["herald_t"] < t).any()


def test_a_box_driven_at_a_wall_stops_at_the_wall():
    import mujoco

    m = mujoco.MjModel.from_xml_string(
        tw.xml(1, np.array([[0.3, 0.0]]), np.array([0.2]), np.array([0.05]))
    )
    d = mujoco.MjData(m)
    d.qvel[0] = tw.IMPULSE / 0.12  # the fastest a push can make a box go
    xs = []
    for _ in range(100):
        mujoco.mj_step(m, d, nstep=tw.SUBSTEPS)
        xs.append(d.qpos[0])
    assert max(xs) > 0.44  # it reached the wall
    assert max(xs) <= tw.HALF - 0.02 - tw.BOX + 5e-3  # soft contact: about 4 mm at the fastest push
