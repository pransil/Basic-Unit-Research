"""Shared scorer for table-world streams."""

import numpy as np

from basic_units.physics import score


def tiny_world(T=40):
    rng = np.random.default_rng(0)
    obs = np.cumsum(rng.normal(0, 0.01, (T, 4)), 0).astype(np.float32)
    obs[10:13, 0] = np.nan  # a gap
    return dict(
        obs=obs, names=np.array(["box0_x", "box0_y", "box0_vx", "box0_vy"]), push_t=np.array([25])
    )


def persistence(obs):
    last = obs.copy()
    for t in range(1, len(obs)):
        m = np.isnan(last[t])
        last[t, m] = last[t - 1, m]
    return last


def test_persistence_scores_one_against_itself():
    w = tiny_world()
    r = score.score(w, persistence(w["obs"]), start=0.0)
    assert abs(r["pos/all/vs_persist"] - 1) < 1e-9
    assert abs(r["vel/all/vs_persist"] - 1) < 1e-9


def test_the_truth_scores_zero():
    w = tiny_world()
    pred = np.roll(w["obs"], -1, 0)  # pred[t] = obs[t + 1]
    r = score.score(w, pred, start=0.0)
    assert r["pos/all/rmse_mm"] == 0 and r["vel/all/vs_persist"] == 0


def test_rmse_is_in_mm():
    w = tiny_world()
    pred = np.roll(w["obs"], -1, 0) + 0.002  # 2 mm off everywhere
    r = score.score(w, pred, start=0.0)
    assert abs(r["pos/all/rmse_mm"] - 2.0) < 1e-3


def test_after_push_counts_one_step():
    w = tiny_world()
    r = score.score(w, persistence(w["obs"]), start=0.0)
    assert r["pos/after_push/n"] == 2  # x and y of the one push row
