"""The SoTA run: a pretrained forecaster (Chronos-2) as a predictor, and the online forecasting
protocol on public CSV series. Chronos itself is never loaded here: a stand-in with its interface."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from basic_units.sota import ChronosPredictor, load_csv, normalise, protocol_scores, run_protocol


class LastValue:
    """Stand-in for a Chronos pipeline: its mean forecast is the last value of each context."""

    def __init__(self):
        self.calls, self.widths = 0, []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.calls += 1
        out_q, out_m = [], []
        for x in inputs:
            x = torch.as_tensor(x)
            self.widths.append(x.shape[-1])
            m = x[..., -1:].float()
            out_m.append(m)
            out_q.append(m[..., None].repeat(1, 1, len(quantile_levels)))
        return out_q, out_m


def test_chronos_predictor_predicts_every_row_from_the_past_only():
    obs = np.random.default_rng(0).normal(size=(40, 3))
    c = ChronosPredictor(LastValue(), context=8, batch=16)
    p = c.predict_all(obs, start=5)
    assert p.shape == obs.shape
    assert np.allclose(p[5:], obs[5:])  # row t predicts t + 1 from obs[: t + 1]: the last value
    assert (p[:5] == 0).all()


def test_chronos_predictor_never_sees_a_target_before_its_prediction():
    obs = np.random.default_rng(0).normal(size=(30, 2))
    later = obs.copy()
    later[20:] += 5
    a, b = (ChronosPredictor(LastValue(), context=6, batch=4).predict_all(x) for x in (obs, later))
    assert np.array_equal(a[:20], b[:20])


def test_chronos_predictor_keeps_to_its_context_and_batches():
    pipe = LastValue()
    ChronosPredictor(pipe, context=5, batch=10).predict_all(np.zeros((25, 2)))
    assert max(pipe.widths) == 5
    assert pipe.calls == 3  # 25 rows in batches of 10


def test_chronos_predictor_multivariate_sends_all_channels_together():
    pipe = LastValue()
    ChronosPredictor(pipe, context=4, batch=8, multivariate=True).predict_all(np.ones((6, 3)))
    assert pipe.calls == 1


# ---------------------------------------------------------------- the online protocol


def write_csv(path, n=200):
    t = np.arange(n)
    rows = ["date,a,b,OT"] + [
        f"2020-01-01 {i},{np.sin(i / 5):.4f},{i % 7},{i * 0.1:.2f}" for i in t
    ]
    path.write_text("\n".join(rows))


def test_load_csv_drops_the_date_and_keeps_the_target_last(tmp_path):
    f = tmp_path / "x.csv"
    write_csv(f)
    data, names = load_csv(f, target="OT")
    assert names == ["a", "b", "OT"]
    assert data.shape == (200, 3) and data.dtype == np.float64


def test_load_csv_can_keep_only_the_target(tmp_path):
    f = tmp_path / "x.csv"
    write_csv(f)
    data, names = load_csv(f, target="OT", univariate=True)
    assert names == ["OT"] and data.shape == (200, 1)


def test_protocol_normalises_with_the_warm_up_only():
    data = np.concatenate([np.zeros((50, 1)), np.full((150, 1), 100.0)])
    data[:50, 0] = np.random.default_rng(0).normal(size=50)
    scaled, mean, std = normalise(data, warm=0.25)
    assert np.isclose(scaled[:50].mean(), 0) and np.isclose(scaled[:50].std(), 1)
    assert scaled[60, 0] > 50  # the later level is not used to scale


def test_protocol_scores_only_the_online_part():
    obs = np.arange(100.0)[:, None]
    perfect = np.vstack([obs[1:], [[0.0]]])  # row t predicts t + 1
    bad_warm = perfect.copy()
    bad_warm[:20] = 1e6
    s = protocol_scores(bad_warm, obs, warm=0.25, target=0)
    assert s["mse"] == 0 and s["mse target"] == 0


def test_protocol_scores_report_the_ratio_to_persistence():
    obs = np.random.default_rng(0).normal(size=(400, 2))
    s = protocol_scores(obs, obs, warm=0.25, target=1)  # predicting the current value
    assert np.isclose(s["ratio to persistence"], 1)


@pytest.mark.parametrize("name", ["persistence", "kalman", "rls forget"])
def test_run_protocol_runs_a_model_on_a_csv(tmp_path, name):
    f = tmp_path / "x.csv"
    write_csv(f)
    row = run_protocol(f, name, target="OT", seed=0)
    assert row["system"] == name and np.isfinite(row["mse"])
    assert row["rows scored"] == 149  # 75% of 200 rows, less the last, which has no target
