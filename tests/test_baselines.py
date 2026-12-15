"""External baselines: textbook online predictors to measure the router against, and bounds on what
the router could do with its own tools (experiments/2026-12-14-baselines.md)."""

from __future__ import annotations

import numpy as np
import pytest

from basic_units import eval as ev
from basic_units.baselines import (
    FixedShareControl,
    Kalman,
    OnlineRNN,
    best_switching,
    build_fixed_share,
)
from basic_units.levels import Levels
from basic_units.utils.config import load_config
from basic_units.world.generator import generate

# ---------------------------------------------------------------- Fixed Share


def feed(c, errors, scale=1.0):
    """Shows the control each tool's error, step by step. Returns the weights after each step."""
    out = []
    for e in errors:
        e = np.asarray(e, float).reshape(c.shape)
        c.observe(None, None, None, e, np.full(c.shape[1], scale))
        out.append(c.value(None))
    return np.array(out)


def test_fixed_share_weights_sum_to_one_and_skip_tools_that_say_nothing():
    c = FixedShareControl(3, 2, eta=0.5, alpha=0.01)
    c.cover = np.array([[True, True], [True, False], [True, True]])
    w = feed(c, np.random.default_rng(0).normal(size=(50, 3, 2)))
    assert np.allclose(w.sum(1), 1)
    assert (w[:, 1, 1] == 0).all()
    assert (w >= 0).all()


def test_fixed_share_starts_equal():
    c = FixedShareControl(4, 3, eta=0.5, alpha=0.01)
    assert np.allclose(c.value(None), 0.25)


def test_fixed_share_moves_to_the_tool_that_is_right_and_back_after_a_switch():
    c = FixedShareControl(2, 1, eta=0.5, alpha=0.01)
    good, bad = 0.0, 2.0
    w = feed(c, [[good, bad]] * 100 + [[bad, good]] * 100)
    assert w[99, 0] > 0.95
    assert w[-1, 1] > 0.95


def test_fixed_share_never_lets_a_weight_fall_below_its_share():
    """The share is what lets it switch back: no weight drops below alpha / n_tools."""
    c = FixedShareControl(2, 1, eta=0.5, alpha=0.02)
    w = feed(c, [[0.0, 3.0]] * 500)
    assert w[:, 1].min() >= 0.02 / 2 - 1e-12


def test_without_share_a_tool_that_was_wrong_long_enough_cannot_come_back_quickly():
    """alpha = 0 is plain exponential weights (Hedge): after a long run its weights are stuck."""
    stuck, shared = (FixedShareControl(2, 1, eta=0.5, alpha=a) for a in (0.0, 0.01))
    errors = [[0.0, 2.0]] * 400 + [[2.0, 0.0]] * 20
    assert feed(stuck, errors)[-1, 1] < 0.5 < feed(shared, errors)[-1, 1]


def test_fixed_share_judges_errors_in_units_of_the_usual_error():
    """The same errors on a channel ten times as noisy move the weights much less."""
    calm, loud = (FixedShareControl(2, 1, eta=0.5, alpha=0.01) for _ in range(2))
    errors = [[0.0, 1.0]] * 5
    assert feed(calm, errors, 1.0)[-1, 0] > feed(loud, errors, 100.0)[-1, 0]


@pytest.mark.slow
def test_fixed_share_runs_the_tools_of_the_router_on_a_world():
    cfg = load_config("configs/units.yaml", ["world.steps=60"])
    stream = generate(cfg["world"], 0)
    n_obs = stream.obs.shape[1]
    model = build_fixed_share(cfg, n_obs, eta=0.5, alpha=0.01)
    assert isinstance(model, Levels)
    assert model.names == cfg["levels"]["use"]
    for obs in stream.obs:
        p = model.step(obs)
    assert p.shape == (n_obs,) and np.isfinite(p).all()
    w = model.weights
    assert np.allclose(w.sum(0), 1) and (w[~model.cover] == 0).all()


# ---------------------------------------------------------------- RLS with forgetting


def ar_stream(a_before, a_after, n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        a = a_before if t < n // 2 else a_after
        x[t] = a * x[t - 1] + rng.normal(scale=0.3)
    return x[:, None]


def late_error(model, x):
    p = np.array([model.step(o) for o in x])
    return float(((p[-200:-1] - x[-199:]) ** 2).mean())


def test_rls_without_forgetting_is_unchanged():
    """forget = 1 is the LinearAR of PR 2, number for number."""
    x = ar_stream(0.9, 0.9, 300)
    old, new = ev.LinearAR(1, 2, 1.0), ev.LinearAR(1, 2, 1.0, forget=1.0)
    assert np.array_equal([old.step(o) for o in x], [new.step(o) for o in x])


def test_rls_with_forgetting_follows_a_change_of_rule():
    x = ar_stream(0.9, -0.9, 2000)
    stuck = late_error(ev.LinearAR(1, 1, 1.0), x)
    follows = late_error(ev.LinearAR(1, 1, 1.0, forget=0.99), x)
    assert follows < 0.15 < stuck  # the noise alone gives 0.09


def test_rls_with_forgetting_stays_finite_on_a_channel_that_never_moves():
    """Forgetting inflates the inverse in directions with no input; it must not blow up."""
    x = np.zeros((3000, 2))
    x[:, 0] = np.random.default_rng(0).normal(size=3000)
    m = ev.LinearAR(2, 2, 1.0, forget=0.95)
    p = np.array([m.step(o) for o in x])
    assert np.isfinite(p).all() and np.isfinite(m._p).all()
    assert np.abs(p[:, 1]).max() < 1e-6


# ---------------------------------------------------------------- Kalman


def test_kalman_finds_a_level_under_noise():
    rng = np.random.default_rng(0)
    x = 3.0 + rng.normal(scale=0.5, size=(2000, 1))
    k = Kalman(1, q_level=1e-3, q_trend=0.0)
    p = np.array([k.step(o).mean for o in x])
    assert abs(p[-500:].mean() - 3.0) < 0.1
    assert p[-500:].std() < 0.1  # it averages the noise, rather than copying it


def test_kalman_with_a_trend_predicts_a_ramp_exactly():
    x = (0.5 * np.arange(200.0))[:, None]
    k = Kalman(1, q_level=1e-2, q_trend=1e-2)
    p = np.array([k.step(o).mean for o in x])
    assert np.allclose(p[-50:-1, 0], x[-49:, 0], atol=1e-3)


def test_kalman_follows_a_jump():
    x = np.where(np.arange(1000) < 500, 0.0, 5.0)[:, None]
    x = x + np.random.default_rng(1).normal(scale=0.1, size=x.shape)
    k = Kalman(1, q_level=0.1, q_trend=0.0)
    p = np.array([k.step(o).mean for o in x])
    assert abs(p[600, 0] - 5.0) < 0.2


def test_kalman_gives_a_positive_variance_per_channel():
    k = Kalman(3, q_level=1e-2, q_trend=1e-4)
    for o in np.random.default_rng(0).normal(size=(50, 3)):
        out = k.step(o)
    assert out.mean.shape == out.var.shape == (3,)
    assert (out.var > 0).all()


def test_kalman_can_stand_in_for_a_tool():
    """As a baseline it is run like every model: step(obs) -> the prediction."""
    k = Kalman(2, q_level=1e-2, q_trend=0.0, tool=True)
    assert k.step(np.ones(2)).shape == (2,)


# ---------------------------------------------------------------- online GRU and LSTM


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_online_rnn_shapes_and_seed(kind):
    x = np.random.default_rng(0).normal(size=(30, 4)).astype(np.float32)
    runs = []
    for _ in range(2):
        m = OnlineRNN(4, kind=kind, hidden=8, window=5, lr=1e-2, seed=3)
        runs.append(np.array([m.step(o) for o in x]))
    assert runs[0].shape == (30, 4)
    assert np.array_equal(runs[0], runs[1])


def test_online_rnn_never_sees_a_target_before_its_prediction():
    """Changing the future changes nothing that was predicted before it."""
    x = np.random.default_rng(0).normal(size=(40, 3)).astype(np.float32)
    y = x.copy()
    y[25:] += 10
    a, b = (OnlineRNN(3, kind="gru", hidden=8, window=4, lr=1e-2, seed=0) for _ in range(2))
    pa, pb = (np.array([m.step(o) for o in s]) for m, s in ((a, x), (b, y)))
    assert np.array_equal(pa[:25], pb[:25])
    assert not np.array_equal(pa[25:], pb[25:])


def test_online_rnn_counts_its_parameters():
    m = OnlineRNN(4, kind="gru", hidden=8, window=5, lr=1e-2, seed=0)
    assert m.params == 3 * (4 * 8 + 8 * 8 + 2 * 8) + 8 * 4 + 4


@pytest.mark.slow
def test_online_gru_learns_a_sequence_that_needs_memory():
    """A period-6 pattern on one channel: persistence is poor, the GRU learns it online."""
    pattern = np.array([0, 1, 0, 0, -1, 0], np.float32)
    x = np.tile(pattern, 500)[:, None]
    m = OnlineRNN(1, kind="gru", hidden=16, window=8, lr=1e-2, seed=0)
    assert late_error(m, x) < 0.05 < late_error(ev.Persistence(), x)


# ---------------------------------------------------------------- the best the router could do


def test_best_switching_with_no_switch_is_the_best_tool_in_hindsight():
    cost = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 3.0]])  # rows: steps, columns: tools
    total, path = best_switching(cost, switches=0)
    assert total == 2.0 and (path == 0).all()


def test_best_switching_puts_its_switches_where_they_pay():
    cost = np.array([[0.0, 1.0]] * 5 + [[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
    for k, expected in ((0, 5.0), (1, 5.0), (2, 0.0)):
        total, path = best_switching(cost, switches=k)
        assert total == expected
        assert total == cost[np.arange(len(cost)), path].sum()
        assert (np.diff(path) != 0).sum() <= k


def test_best_switching_without_a_limit_takes_the_best_tool_on_every_step():
    cost = np.random.default_rng(0).random((50, 4))
    total, path = best_switching(cost, switches=None)
    assert np.isclose(total, cost.min(1).sum())
    assert (path == cost.argmin(1)).all()


def test_best_switching_never_uses_a_tool_that_says_nothing():
    cost = np.array([[0.0, 1.0], [0.0, 1.0]])
    covers = np.array([False, True])
    for k in (0, 1, None):
        _, path = best_switching(cost, switches=k, covers=covers)
        assert (path == 1).all()


def test_more_switches_never_cost_more():
    cost = np.random.default_rng(1).random((200, 3))
    totals = [best_switching(cost, switches=k)[0] for k in (0, 1, 3, 10, None)]
    assert all(a >= b - 1e-9 for a, b in zip(totals, totals[1:], strict=False))
