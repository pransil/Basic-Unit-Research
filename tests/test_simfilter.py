"""The simulator inside a particle filter (basic_units/physics/simfilter.py).

Needs Genesis (not in the repo's environment; skipped there). Run with the Genesis environment, e.g.
    PYTHONPATH=. /path/to/genesis-venv/bin/python -m pytest tests/test_simfilter.py
Each test builds a small scene, so all are marked slow.
"""

from __future__ import annotations

import numpy as np
import pytest

gs = pytest.importorskip("genesis")

from basic_units.physics.simfilter import (  # noqa: E402
    SD,
    Prediction,
    PushActor,
    SimFilter,
    Theta,
    importance_log_weights,
)

pytestmark = pytest.mark.slow
B = 2


def stream(steps: int, seed: int = 0) -> np.ndarray:
    """Two boxes at rest, then box 0 slides right from step 20; sensor rows of world v1's layout
    (x, y, vx, vy per box, pusher x, y, three lamps)."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((steps, 4 * B + 5))
    obs[:, 0:2] = [-0.2, 0.0]
    obs[:, 4:6] = [0.3, 0.3]
    for t in range(20, steps):
        v = max(0.5 - 0.013 * (t - 20), 0.0)
        obs[t, 2] = v
        obs[t, 0] = obs[t - 1, 0] + 0.01 * v
    obs[:, 4 * B : 4 * B + 2] = [0.45, 0.0]
    obs[:, : 4 * B] += rng.normal(0, 0.003, (steps, 4 * B))
    return obs


def test_importance_weights_cancel_when_the_proposal_rate_equals_the_hazard():
    pushed = np.array([True, False, True])
    near = np.ones(3, bool)
    lw = importance_log_weights(pushed, near, hazard=0.1, eps=0.1)
    assert np.allclose(lw, 0)
    lw = importance_log_weights(pushed, near, hazard=0.01, eps=0.3)
    assert lw[0] == pytest.approx(np.log(0.01 / 0.3)) and lw[1] == pytest.approx(np.log(0.99 / 0.7))


def test_a_step_returns_the_prediction_particles_and_weights_and_is_deterministic_by_seed():
    obs = stream(30)
    outs = []
    for _ in range(2):
        f = SimFilter(B, particles=8, seed=3, theta=Theta.fixed(B, 0.2, 0.175))
        last = [f.step(o) for o in obs][-1]
        outs.append(last)
    a, b = outs
    assert a.mean.shape == (B, 4) and a.var.shape == (B, 4)
    assert a.particles.shape == (B, 8, 4) and a.weights.shape == (B, 8)
    assert np.allclose(a.weights.sum(1), 1)
    assert np.all(a.var > 0)
    assert np.array_equal(a.mean, b.mean)


def test_the_prediction_of_a_step_does_not_depend_on_the_observation_it_predicts():
    obs = stream(30)
    f1 = SimFilter(B, particles=8, seed=1, theta=Theta.fixed(B, 0.2, 0.175))
    f2 = SimFilter(B, particles=8, seed=1, theta=Theta.fixed(B, 0.2, 0.175))
    for o in obs[:25]:
        p1, p2 = f1.step(o), f2.step(o)
    assert np.array_equal(p1.mean, p2.mean)  # both predict row 25 before seeing it


def test_a_forecast_leaves_the_filter_as_it_was_and_uses_its_own_random_stream():
    obs = stream(40)
    f1 = SimFilter(B, particles=8, seed=2, theta=Theta.fixed(B, 0.2, 0.175))
    f2 = SimFilter(B, particles=8, seed=2, theta=Theta.fixed(B, 0.2, 0.175))
    for t, o in enumerate(obs):
        p1, p2 = f1.step(o), f2.step(o)
        if t == 25:
            fc = f1.forecast((3, 5))
            assert set(fc) == {3, 5} and fc[5].particles.shape == (B, 8, 4)
    # Genesis restores a saved state to float32 rounding (measured about 1e-9 m), not always bit for bit
    assert np.allclose(p1.particles, p2.particles, rtol=0, atol=1e-7)


def test_the_reset_is_gated_by_the_innovation_alone():
    obs = stream(30)
    obs[25:, 0] += 0.2  # box 0 jumps 20 cm: no particle explains it
    for theta in (Theta.fixed(B, 0.2, 0.175), Theta.learned(B, 8, np.random.default_rng(0))):
        f = SimFilter(B, particles=8, seed=0, theta=theta)
        for o in obs:
            f.step(o)
        assert f.resets[0] >= 1


def test_a_hidden_box_is_predicted_without_weighing_and_the_cloud_spreads():
    obs = stream(40)
    obs[25:, 0:4] = np.nan
    f = SimFilter(B, particles=16, seed=0, theta=Theta.fixed(B, 0.2, 0.175))
    out = [f.step(o) for o in obs]
    assert np.all(np.isfinite(out[-1].mean))
    assert out[-1].var[0, 0] > out[24].var[0, 0]


def test_the_push_actor_proposes_only_for_the_box_nearest_the_pusher():
    obs = stream(30)
    actor = PushActor(impulse=0.15, aim=0.3, base_rate=0.5)
    f = SimFilter(B, particles=16, seed=0, theta=Theta.fixed(B, 0.2, 0.175), actor=actor)
    for o in obs[:10]:
        f.step(o)
    # the pusher sits at (0.45, 0): box 1 at (0.3, 0.3) is nearer than box 0 at (-0.2, 0)
    assert f.last_pushed[1].any() and not f.last_pushed[0].any()


def test_log_density_is_the_defended_mixture_density_and_nan_for_a_hidden_box():
    parts = np.zeros((2, 2, 4))
    parts[0, 1, 0] = 0.01
    w = np.array([[0.5, 0.5], [1.0, 0.0]])
    p = Prediction(parts.mean(1), np.ones((2, 4)), parts, w, np.zeros(2))
    row = np.full(4 * 2 + 5, np.nan)
    row[0:4] = 0.0
    ld = p.log_density(row, defensive=0.0)
    assert np.isnan(ld[1])
    norm = -np.log(SD * np.sqrt(2 * np.pi)).sum()
    by_hand = np.log(0.5 + 0.5 * np.exp(-((0.01 / SD[0]) ** 2) / 2)) + norm
    assert ld[0] == pytest.approx(by_hand)
    far = row.copy()
    far[0] = 0.4  # far from every particle: the defensive share sets a floor
    assert p.log_density(far)[0] > p.log_density(far, defensive=0.0)[0]


def test_resampling_roughens_positions_so_no_two_particles_coincide():
    f = SimFilter(B, particles=8, seed=4, theta=Theta.fixed(B, 0.2, 0.175), rough=0.001)
    f.step(stream(1)[0])
    w = np.zeros(8)
    w[0] = 1.0  # every copy comes from particle 0
    f._resample(0, w)
    xy = f._x(0)[:, :2]
    assert len(np.unique(xy[:, 0])) == 8
    assert np.abs(xy - xy.mean(0)).max() < 0.006  # a few roughening sd, not a re-seed


def test_a_persistent_five_sigma_bias_at_rest_re_seeds_the_cloud():
    """C1-review-2 section 3: a cloud collapsed in the wrong place, where NIS stays far below `lost`."""
    obs = np.zeros((60, 4 * B + 5))
    obs[:, 0:2] = [-0.2, 0.0]
    obs[:, 4:6] = [0.3, 0.3]
    obs[:, 4 * B : 4 * B + 2] = [0.45, 0.0]
    f = SimFilter(B, particles=8, seed=5, theta=Theta.fixed(B, 0.2, 0.175))
    for o in obs[:30]:
        f.step(o)
    obs[30:, 0] += 5 * SD[0]  # the box is 15 mm from where the cloud sits, at rest
    for o in obs[30:]:
        p = f.step(o)
    assert f.resets[0] >= 1
    assert abs(p.mean[0, 0] - obs[-1, 0]) < 2 * SD[0]
