"""Plain Kalman baseline for the table worlds: a Coulomb slide per box, no simulator."""

import numpy as np
import pytest

from basic_units.physics import kalman
from basic_units.physics import score as shared
from basic_units.physics import table_world as v1
from basic_units.physics import table_world_v2 as v2


def test_slide_loses_mu_g_dt_of_speed_per_step():
    s, _ = kalman.step(np.array([0.0, 0.0, 0.5, 0.0]), mu=0.1)
    assert s[2] == pytest.approx(0.5 - 0.1 * 9.81 * 0.01)
    assert s[0] == pytest.approx(0.01 * 0.5 * (0.5 + s[2]))


def test_a_box_at_rest_stays_at_rest_and_a_slow_one_stops():
    s, _ = kalman.step(np.array([0.1, 0.2, 0.0, 0.0]), mu=0.1)
    np.testing.assert_array_equal(s, [0.1, 0.2, 0.0, 0.0])
    s, _ = kalman.step(np.array([0.0, 0.0, 0.001, 0.0]), mu=0.1)
    assert s[2] == 0.0


def test_the_wall_stops_a_box():
    s, _ = kalman.step(np.array([0.449, 0.0, 1.0, 0.0]), mu=0.1)
    assert s[0] <= kalman.LIM and s[2] < 0


@pytest.fixture(scope="module")
def w1():
    return v1.generate(seed=500, steps=1500)


def persistence(obs):
    last = obs.copy()
    for t in range(1, len(obs)):
        m = np.isnan(last[t])
        last[t, m] = last[t - 1, m]
    return last


def test_predictions_have_the_stream_shape_and_no_gaps(w1):
    r = kalman.run(w1)
    box = [i for i, n in enumerate(w1["names"]) if str(n).startswith("box")]
    assert r["pred"].shape == w1["obs"].shape
    assert not np.isnan(
        r["pred"][:-1, box]
    ).any()  # it predicts every box on every step, seen or not
    assert r["bits"].shape == (len(w1["obs"]), len(w1["mass"]))


def test_beats_persistence_on_velocity(w1):
    r = shared.score(w1, kalman.run(w1)["pred"])
    assert r["vel/all/vs_persist"] < 1


def test_runs_on_world_v2_with_a_budget():
    w = v2.generate(seed=501, steps=600)
    chosen = v2.round_robin(600, v2.N_BOXES, v2.BUDGET)
    seen_obs = v2.apply_budget(w, chosen)
    r = kalman.run(w, obs=seen_obs)
    box = [i for i, n in enumerate(w["names"]) if str(n).startswith("box")]
    assert not np.isnan(r["pred"][:-1, box]).any()
    s = shared.score(w, r["pred"], seen=~np.isnan(seen_obs))
    assert np.isfinite(s["pos/all/rmse_mm"])


def test_a_resting_box_gets_the_resting_process_noise(w1):
    f = kalman.Tracker(w1, q_rest=1e-4)
    f.start(np.zeros((len(w1["mass"]), 4)))
    f.predict()
    v = f.variance()
    f2 = kalman.Tracker(w1)
    f2.start(np.zeros((len(w1["mass"]), 4)))
    f2.predict()
    assert v[0, 2] < f2.variance()[0, 2]
