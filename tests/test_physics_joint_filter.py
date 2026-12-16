"""Joint particle filter over all boxes of world v2, with MuJoCo as the transition."""

import numpy as np
import pytest

from basic_units.physics import joint_filter as jf
from basic_units.physics import table_world_v2 as v2


@pytest.fixture(scope="module")
def w():
    return v2.generate(seed=501, steps=400)


def test_state_layout_round_trips(w):
    f = jf.JointFilter(n_particles=4, seed=0)
    f.set_boxes(np.arange(5 * 3).reshape(5, 3) * 0.01, np.arange(5 * 3).reshape(5, 3) * 0.1)
    xyyaw, v = f.boxes()
    np.testing.assert_allclose(xyyaw[0], np.arange(15).reshape(5, 3) * 0.01, atol=1e-9)
    np.testing.assert_allclose(v[0], np.arange(15).reshape(5, 3) * 0.1, atol=1e-9)


def test_parameters_start_in_the_prior_and_stay_there_after_roughening():
    f = jf.JointFilter(n_particles=256, seed=0)
    for _ in range(50):
        f.roughen()
    assert f.friction.min() >= 0.05 and f.friction.max() <= 0.3
    assert f.mass.min() >= 0.12 and f.mass.max() <= 0.3


def test_with_the_true_parameters_and_state_one_step_matches_the_world(w):
    f = jf.JointFilter(n_particles=4, seed=0, true_params=(w["mass"], w["friction"]))
    t = 120  # a step with no push next
    assert t + 1 not in set(w["push_t"])
    tb = w["true_box"]
    f.set_boxes(tb[t][:, [0, 1, 2]], tb[t][:, [3, 4, 5]])
    f.predict()
    xyyaw, v = f.boxes()
    np.testing.assert_allclose(xyyaw[0][:, :2], tb[t + 1][:, :2], atol=1e-4)
    np.testing.assert_allclose(v[0][:, :2], tb[t + 1][:, 3:5], atol=1e-2)


def test_weights_stay_normalised_and_ess_in_range(w):
    f = jf.JointFilter(n_particles=32, seed=0)
    r = f.run(w, steps=60)
    assert abs(f.weights.sum() - 1) < 1e-9
    assert 1 <= f.ess() <= 32
    assert r["pred"].shape == w["obs"][:60].shape


def test_predicts_every_box_and_averages_sensor_noise_on_resting_boxes(w):
    # sensor noise is 3 mm; a filter that only copied readings would be about 3 mm off, one that averages is below
    obs = v2.apply_budget(w, v2.round_robin(400, v2.N_BOXES, v2.BUDGET))
    r = jf.JointFilter(n_particles=32, seed=0).run(w, obs=obs)
    names = [str(n) for n in w["names"]]
    box = [i for i, n in enumerate(names) if n.startswith("box")]
    assert not np.isnan(r["pred"][:-1, box]).any()
    tb, sq = w["true_box"], []
    for b in range(v2.N_BOXES):
        cols = [names.index(f"box{b}_x"), names.index(f"box{b}_y")]
        still = np.linalg.norm(tb[:, b, 3:5], axis=1) < 1e-3
        ok = still[1:] & still[:-1] & ~((tb[1:, b, 0] > 0.05) & (tb[1:, b, 0] < 0.17))
        ok[:100] = False
        sq.append((r["pred"][:-1, cols] - tb[1:, b, :2])[ok] ** 2)
    sq = np.concatenate(sq)
    assert len(sq) > 200
    assert np.sqrt(sq.mean()) < 0.002
