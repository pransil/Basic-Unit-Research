"""Table world v2: box collisions, yaw and a sensing budget. Invariants, not golden numbers."""

import numpy as np
import pytest

from basic_units.physics import table_world_v2 as v2

STEPS = 1000  # seed 500 has 15 logged collisions in its first 1,000 steps


@pytest.fixture(scope="module")
def w():
    return v2.generate(seed=500, steps=STEPS)


def test_same_seed_same_stream_and_a_shorter_run_is_a_prefix(w):
    # nothing in row t depends on what happens after t
    short = v2.generate(seed=500, steps=400)
    for k in ("obs", "true_box"):
        np.testing.assert_array_equal(short[k], w[k][:400])
    np.testing.assert_array_equal(short["mass"], w["mass"])
    np.testing.assert_array_equal(short["push_t"], w["push_t"][w["push_t"] < 400])


def test_columns_and_shapes(w):
    B = v2.N_BOXES
    assert w["true_box"].shape == (STEPS, B, 6)
    names = [str(n) for n in w["names"]]
    assert names[:6] == ["box0_x", "box0_y", "box0_yaw", "box0_vx", "box0_vy", "box0_wz"]
    assert w["obs"].shape == (STEPS, len(names))


def test_push_impulse_and_spin_follow_the_formulas():
    import mujoco

    m = mujoco.MjModel.from_xml_string(
        v2.xml(np.array([[0.0, 0.0]]), np.array([0.2]), np.array([0.1]))
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dv, dw = v2.apply_push(m, d, box=0, direction=np.array([1.0, 0.0]), offset=0.01, mass=0.2)
    np.testing.assert_allclose(d.qvel[:2], [v2.IMPULSE / 0.2, 0.0])
    izz = 0.2 * (2 * v2.BOX) ** 2 / 6
    np.testing.assert_allclose(d.qvel[5], -0.01 * v2.IMPULSE / izz)
    np.testing.assert_allclose(m.body_inertia[1][2], izz, rtol=1e-6)  # MuJoCo's own inertia agrees
    assert dw == pytest.approx(d.qvel[5])


def test_a_centred_push_does_not_spin():
    import mujoco

    m = mujoco.MjModel.from_xml_string(
        v2.xml(np.array([[0.0, 0.0]]), np.array([0.2]), np.array([0.1]))
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    v2.apply_push(m, d, box=0, direction=np.array([0.6, 0.8]), offset=0.0, mass=0.2)
    assert d.qvel[5] == 0.0


def test_boxes_collide_and_trade_momentum(w):
    assert len(w["collide_t"]) >= 3
    # at a collision, the box that was still gains speed
    gains = []
    for t, i, j in zip(w["collide_t"], w["collide_a"], w["collide_b"], strict=True):
        sp = np.linalg.norm(w["true_box"][:, :, 3:5], axis=2)
        if t >= 2 and t + 3 < STEPS:
            slow = i if sp[t - 2, i] < sp[t - 2, j] else j
            gains.append(sp[t + 3, slow] - sp[t - 2, slow])
    assert np.median(gains) > 0.05


def test_boxes_spin_and_yaw_is_observed_modulo_a_quarter_turn(w):
    assert np.abs(w["true_box"][:, :, 5]).max() > 1.0  # rad/s
    names = [str(n) for n in w["names"]]
    yaw = w["obs"][:, [k for k, n in enumerate(names) if n.endswith("_yaw")]]
    yaw = yaw[~np.isnan(yaw)]
    assert yaw.min() >= -np.pi / 4 - 0.1 and yaw.max() <= np.pi / 4 + 0.1  # + sensor noise


def test_boxes_stay_upright_and_inside(w):
    assert np.abs(w["true_box"][:, :, :2]).max() <= v2.HALF - 0.02 - v2.BOX + 5e-3
    assert w["max_tilt"] < 0.2  # rad


def test_budget_hides_unread_boxes():
    w = v2.generate(seed=501, steps=300)
    chosen = v2.round_robin(300, v2.N_BOXES, v2.BUDGET)
    assert (chosen.sum(1) == v2.BUDGET).all()
    seen_obs = v2.apply_budget(w, chosen)
    names = [str(n) for n in w["names"]]
    for b in range(v2.N_BOXES):
        cols = [k for k, n in enumerate(names) if n.startswith(f"box{b}_")]
        assert np.isnan(seen_obs[~chosen[:, b]][:, cols]).all()
        np.testing.assert_array_equal(
            seen_obs[chosen[:, b]][:, cols], w["obs"][chosen[:, b]][:, cols]
        )
    other = [k for k, n in enumerate(names) if not n.startswith("box")]
    np.testing.assert_array_equal(
        seen_obs[:, other], w["obs"][:, other]
    )  # pusher and lamps always seen


def test_over_budget_is_refused():
    w = v2.generate(seed=501, steps=10)
    chosen = np.ones((10, v2.N_BOXES), bool)
    with pytest.raises(ValueError):
        v2.apply_budget(w, chosen)
