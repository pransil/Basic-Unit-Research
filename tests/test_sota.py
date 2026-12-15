"""The SoTA run: a pretrained forecaster (Chronos-2) as a predictor, and the online forecasting
protocol on public CSV series. Chronos itself is never loaded here: a stand-in with its interface."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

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


# ---------------------------------------------------------------- OneNet (needs the fork and einops)

ONENET = os.environ.get("ONENET_ROOT", "")
needs_onenet = pytest.mark.skipif(
    not (ONENET and Path(ONENET, "exp", "exp_onenet_fsnet.py").exists())
    or importlib.util.find_spec("einops") is None
    or importlib.util.find_spec("pandas") is None,
    reason="set ONENET_ROOT to a checkout of the OneNet fork, and run with einops and pandas",
)


@pytest.mark.slow
@needs_onenet
def test_onenet_predicts_every_step_and_never_sees_a_target_first():
    from basic_units.sota import OneNetPredictor

    x = np.random.default_rng(0).normal(size=(30, 3)).astype(np.float32)
    later = x.copy()
    later[20:] += 5
    runs = []
    for s in (x, later):
        m = OneNetPredictor(3, ONENET, seq_len=8, seed=0)
        runs.append(np.array([m.step(o) for o in s]))
    assert runs[0].shape == (30, 3) and np.isfinite(runs[0]).all()
    assert np.array_equal(runs[0][:20], runs[1][:20])
    assert not np.array_equal(runs[0][20:], runs[1][20:])


@pytest.mark.slow
@needs_onenet
def test_onenet_is_the_same_twice_for_one_seed():
    x = np.random.default_rng(1).normal(size=(20, 2)).astype(np.float32)
    from basic_units.sota import OneNetPredictor

    a, b = (OneNetPredictor(2, ONENET, seq_len=6, seed=3) for _ in range(2))
    assert np.array_equal([a.step(o) for o in x], [b.step(o) for o in x])


@pytest.mark.slow
@needs_onenet
def test_onenet_can_train_on_the_warm_up_first():
    from basic_units.sota import OneNetPredictor

    x = np.random.default_rng(2).normal(size=(80, 2)).astype(np.float32)
    m = OneNetPredictor(2, ONENET, seq_len=6, seed=0)
    m.pretrain(x[:50], epochs=1, batch_size=8)
    p = np.array([m.step(o) for o in x])
    assert np.isfinite(p).all()


def test_onenet_is_refused_without_its_code(tmp_path):
    from basic_units.sota import OneNetPredictor

    with pytest.raises(FileNotFoundError):
        OneNetPredictor(2, tmp_path, seq_len=6, seed=0)


@pytest.mark.slow
@needs_onenet
def test_run_protocol_runs_onenet_on_a_csv(tmp_path, monkeypatch):
    import basic_units.sota as sota

    f = tmp_path / "x.csv"
    write_csv(f, n=160)
    monkeypatch.setitem(sota.SETTINGS, "onenet", sota.SETTINGS["onenet"] | {"seq_len": 8})
    row = run_protocol(f, "onenet", target="OT", seed=0)
    assert row["rows scored"] == 119 and np.isfinite(row["mse"])


@pytest.mark.parametrize("missing", ["chronos", "boto3", "requests"])
def test_load_chronos_names_the_flags_it_needs(monkeypatch, missing):
    """An s3:// model needs chronos-forecasting, boto3 and requests; the error says how to add
    them, before anything is downloaded."""
    import sys

    from basic_units.sota import load_chronos

    monkeypatch.setitem(sys.modules, missing, None)  # makes `import <missing>` fail
    with pytest.raises(ImportError, match="--with requests"):
        load_chronos("s3://autogluon/chronos-2")


def test_the_chronos_model_defaults_to_chronos_3_mini_and_can_be_chosen(monkeypatch):
    import importlib

    import basic_units.sota as sota

    monkeypatch.delenv("CHRONOS_MODEL", raising=False)
    assert importlib.reload(sota).SETTINGS["chronos"]["model"] == "amazon/chronos-3-mini"
    monkeypatch.setenv("CHRONOS_MODEL", "amazon/chronos-2")
    assert importlib.reload(sota).SETTINGS["chronos"]["model"] == "amazon/chronos-2"
    monkeypatch.delenv("CHRONOS_MODEL")
    importlib.reload(sota)


def _sota_script():
    path = Path(__file__).parent.parent / "experiments" / "2026-12-14-sota.py"
    spec = importlib.util.spec_from_file_location("sota_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_worlds_keeps_every_finished_row_when_a_later_one_fails(tmp_path, monkeypatch, capsys):
    script = _sota_script()
    real_generate = script.generate

    def short(world_cfg, seed):
        return real_generate({**world_cfg, "steps": 2000}, seed)

    calls = []

    def predict(system, obs, seed, pipeline=None):
        calls.append(system)
        if len(calls) > 1:
            raise RuntimeError("stopped")
        out = np.zeros(obs.shape)
        out[1:] = obs[:-1]
        return out

    monkeypatch.setattr(script, "generate", short)
    monkeypatch.setattr(script, "predict_world", predict)
    monkeypatch.setattr(script, "new_run_dir", lambda *a: tmp_path)
    with pytest.raises(RuntimeError):
        script.worlds(500, 2, ["persistence"], ["shift"])
    import json

    saved = json.loads((tmp_path / "results.json").read_text())
    assert [(r["world"], r["seed"]) for r in saved["rows"]] == [("shift", 500)]
    printed = capsys.readouterr().out
    assert str(tmp_path) in printed  # the run dir is named before the first row
    assert "lamps" in printed and "noise" in printed  # every row shows its groups
