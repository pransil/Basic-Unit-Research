"""Readers that choose which boxes to read under world v2's sensing budget, and the runner that scores them."""

import numpy as np
import pytest

from basic_units.physics import attention as at
from basic_units.physics import kalman
from basic_units.physics import table_world_v2 as v2

T = 500


@pytest.fixture(scope="module")
def w():
    return v2.generate(seed=502, steps=T)


class Spy(at.RoundRobin):
    def __init__(self):
        super().__init__()
        self.views = []

    def choose(self, view):
        self.views.append({k: np.copy(v) for k, v in view.items()})
        return super().choose(view)


@pytest.mark.parametrize(
    "make",
    [
        at.RoundRobin,
        at.RandomReader,
        at.VarianceReader,
        at.LearnedReader,
        at.StalestReadable,
        at.PusherNear,
    ],
)
def test_every_reader_keeps_the_budget(w, make):
    r = at.run(w, make(), steps=200)
    assert (r["chosen"][1:200].sum(1) == v2.BUDGET).all()


def test_the_reader_sees_only_what_is_always_visible_and_the_filter(w):
    spy = Spy()
    at.run(w, spy, steps=120)
    names = [str(n) for n in w["names"]]
    pusher = [names.index("pusher_x"), names.index("pusher_y")]
    lamps = [names.index(n) for n in ("lamp_rule", "lamp_random", "lamp_herald")]
    for view in spy.views:
        assert set(view) == {"t", "pusher", "lamps", "mean", "var", "since"}
        t = int(view["t"])
        np.testing.assert_array_equal(view["pusher"], w["obs"][t, pusher])
        np.testing.assert_array_equal(view["lamps"], w["obs"][t, lamps])


def test_unread_boxes_never_reach_the_filter(w):
    r = at.run(w, at.VarianceReader(), steps=300)
    seen = v2.apply_budget({**w, "obs": w["obs"][:300]}, r["chosen"][:300])
    ref = kalman.run({**w, "obs": w["obs"][:300]}, obs=seen, q_rest=at.Q_REST)
    np.testing.assert_allclose(r["pred"][:299], ref["pred"][:299], atol=1e-6, equal_nan=True)


def test_hindsight_reads_the_readable_boxes_whose_truth_costs_the_most_bits():
    truth = np.zeros((1, 5, 6))
    truth[0, 3, 0] = 0.2
    truth[0, 1, 1] = 0.1
    truth[0, 4, 0] = (
        0.05  # close to the prediction, but the prediction is so broad that it costs the most bits
    )
    truth[0, 2, 0] = 0.4  # the furthest, but occluded at t: reading it would give nothing
    readable = np.ones((1, 5), bool)
    readable[0, 2] = False
    reader = at.Hindsight(truth, readable)
    var = np.full((5, 4), 0.01)
    var[4] = 100.0
    view = dict(
        t=0,
        pusher=np.zeros(2),
        lamps=np.zeros(3),
        mean=np.zeros((5, 6)),
        var=var,
        since=np.zeros(5),
    )
    assert sorted(reader.choose(view)) == [3, 4]


def test_logistic_learns_a_known_rule():
    rng = np.random.default_rng(0)
    m = at.Logistic(4, lr=0.1)
    for _ in range(3000):
        x = rng.normal(0, 1, 4)
        x[0] = 1.0  # feature 0 is the bias
        m.learn(x, float(x[2] > 0.5))
    xs = rng.normal(0, 1, (1000, 4))
    xs[:, 0] = 1.0
    acc = np.mean((np.array([m.p(x) for x in xs]) > 0.5) == (xs[:, 2] > 0.5))
    assert acc > 0.9


def test_bits_match_the_gaussian_formula():
    obs = np.array([[0.0], [0.1]])
    pred = np.array([[0.1], [np.nan]])
    var = np.array([[0.01], [np.nan]])
    b = at.bits(obs, pred, var, defensive=0.0)
    expect = (0.5 * 0.0**2 / 0.01 + 0.5 * np.log(2 * np.pi * 0.01)) / np.log(2)
    assert b[0, 0] == pytest.approx(expect)
    assert np.isnan(b[1, 0])


def test_the_lookahead_oracle_leaves_the_real_filter_untouched(w):
    r = at.run(w, at.Lookahead(), steps=300)
    seen = v2.apply_budget({**w, "obs": w["obs"][:300]}, r["chosen"][:300])
    ref = kalman.run({**w, "obs": w["obs"][:300]}, obs=seen, q_rest=at.Q_REST)
    np.testing.assert_allclose(r["pred"][:299], ref["pred"][:299], atol=1e-6, equal_nan=True)
    assert (r["chosen"][1:300].sum(1) == v2.BUDGET).all()


def test_the_lookahead_oracle_beats_round_robin_in_bits(w):
    short = {**w, "obs": w["obs"][:T]}
    la = at.run(w, at.Lookahead(), steps=T)
    rr = at.run(w, at.RoundRobin(), steps=T)
    assert at.bits_per_box_step(short, la["pred"], la["var"], start=0.0) < at.bits_per_box_step(
        short, rr["pred"], rr["var"], start=0.0
    )


def _view(t, var, mean=None, since=None):
    return dict(
        t=t,
        pusher=np.array([np.nan, np.nan]),
        lamps=np.zeros(3),
        mean=np.zeros((5, 6)) if mean is None else mean,
        var=var,
        since=np.zeros(5) if since is None else since,
    )


def test_the_learned_reader_reads_the_box_whose_prediction_is_broadest():
    reader = at.LearnedReader(explore=0.0, seed=0)
    mean = np.zeros((5, 6))
    mean[:, 0] = [-0.3, -0.15, 0.0, 0.15, 0.3]
    since = np.zeros(5)
    for t in range(50):  # learn the floor: reads give no surprise
        pick = reader.choose(_view(t, np.full((5, 4), 1e-5), mean, since))
        for b in pick:
            reader.observe(t, b, False, 1e-6)
        since += 1
        since[pick] = 0
    var = np.full((5, 4), 1e-5)
    var[3] = 1e-2
    assert 3 in reader.choose(_view(50, var, mean, since))


def test_stalest_readable_learns_to_skip_a_box_whose_reads_return_nothing():
    reader = at.StalestReadable()
    mean = np.zeros((5, 6))
    mean[:, 0] = [-0.3, -0.15, 0.1, 0.15, 0.3]
    picks, since = [], np.zeros(5)
    for t in range(400):
        pick = reader.choose(_view(t, np.full((5, 4), 1e-5), mean, since))
        picks.append(pick)
        since += 1
        since[pick] = 0
        for b in pick:
            if b != 2:
                reader.observe(t, b, False, 1e-6)
    assert np.mean([2 in p for p in picks[200:]]) < 0.2  # round robin tries it on 40% of steps


def test_pusher_near_reads_the_box_by_the_pusher_when_all_are_equally_stale():
    reader = at.PusherNear(bonus=2.0)
    mean = np.zeros((5, 6))
    mean[:, 0] = [-0.3, -0.15, 0.0, 0.15, 0.3]
    view = _view(0, np.full((5, 4), 1e-5), mean, np.full(5, 3.0))
    view["pusher"] = np.array([0.16, 0.0])
    assert 3 in reader.choose(view)
