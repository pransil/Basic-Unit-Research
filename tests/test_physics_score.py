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


def v2_world(T=60):
    rng = np.random.default_rng(1)
    names = [f"box0_{k}" for k in ("x", "y", "yaw", "vx", "vy", "wz")]
    obs = np.cumsum(rng.normal(0, 0.01, (T, 6)), 0).astype(np.float32)
    return dict(obs=obs, names=np.array(names), push_t=np.array([30]), collide_t=np.array([40]))


def test_v2_groups_are_scored():
    w = v2_world()
    r = score.score(w, persistence(w["obs"]), start=0.0)
    for g in ("pos", "vel", "yaw", "spin"):
        assert abs(r[f"{g}/all/vs_persist"] - 1) < 1e-9
    assert r["pos/after_collision/n"] == 2


def test_yaw_error_wraps_at_a_quarter_turn():
    w = v2_world()
    w["obs"][:, 2] = np.pi / 4 - 0.01
    pred = np.roll(w["obs"], -1, 0).copy()
    pred[:, 2] = -np.pi / 4 + 0.01  # 0.02 rad away across the wrap, not almost pi/2
    r = score.score(w, pred, start=0.0)
    assert abs(r["yaw/all/rmse_mm"] - 20.0) < 1e-3  # reported in mrad for yaw


def test_with_a_budget_persistence_carries_what_the_learner_saw():
    w = v2_world()
    seen = np.ones_like(w["obs"], bool)
    seen[20:40, :] = False  # the learner did not read the box for 20 steps
    learner = w["obs"].copy()
    learner[~seen] = np.nan
    r = score.score(w, persistence(learner), start=0.0, seen=seen)
    assert abs(r["pos/all/vs_persist"] - 1) < 1e-9
    assert r["pos/unread/n"] == 2 * 20  # targets at 21..40 predicted from a row not read
    full = score.score(w, persistence(w["obs"]), start=0.0)
    assert r["pos/all/rmse_mm"] > full["pos/all/rmse_mm"]


def test_moving_counts_only_values_of_boxes_that_move():
    w = v2_world()
    tb = np.zeros((60, 1, 6), np.float32)
    tb[10:20, 0, 3] = 0.3  # the box moves on rows 10..19
    w["true_box"] = tb
    r = score.score(w, persistence(w["obs"]), start=0.0)
    assert r["pos/moving/n"] == 2 * 10  # targets at rows 10..19, x and y
