"""The entry point: a run dir that is enough to reproduce the run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from basic_units import run
from basic_units.utils.config import load_config

BASE = Path(__file__).parents[1] / "configs" / "base.yaml"
SHORT = "world.steps=400"


def launch(runs_root, *argv):
    """Run the CLI in-process and return the run dir it created."""
    before = set(runs_root.glob("*"))
    assert run.main([str(a) for a in argv]) == 0
    (created,) = set(runs_root.glob("*")) - before
    return created


def test_run_dir_holds_config_metadata_and_metrics(runs_root):
    d = launch(runs_root, "--config", BASE, "--set", "seed=7", SHORT)
    assert {p.name for p in d.iterdir()} == {
        "config.yaml",
        "meta.json",
        "metrics.jsonl",
        "summary.json",
        "errors.npz",
    }
    assert yaml.safe_load((d / "config.yaml").read_text()) == load_config(BASE, ["seed=7", SHORT])
    meta = json.loads((d / "meta.json").read_text())
    assert meta["seed"] == 7 and meta["git"]["sha"]


def test_same_seed_gives_same_numbers(runs_root):
    a = launch(runs_root, "--config", BASE, "--set", "seed=3", SHORT)
    b = launch(runs_root, "--config", BASE, "--set", "seed=3", SHORT)
    assert (a / "metrics.jsonl").read_text() == (b / "metrics.jsonl").read_text() != ""


def test_different_seed_gives_different_numbers(runs_root):
    a = launch(runs_root, "--config", BASE, "--set", "seed=3", SHORT)
    b = launch(runs_root, "--config", BASE, "--set", "seed=4", SHORT)
    assert (a / "metrics.jsonl").read_text() != (b / "metrics.jsonl").read_text()


def test_a_run_reproduces_from_its_own_saved_config(runs_root):
    a = launch(runs_root, "--config", BASE, "--set", "seed=3", SHORT, "world.n_noise=4")
    b = launch(runs_root, "--config", a / "config.yaml")
    for name in ("config.yaml", "metrics.jsonl"):
        assert (a / name).read_text() == (b / name).read_text()


def test_set_accepts_both_spellings(runs_root):
    d = launch(runs_root, "--config", BASE, "--set", "seed=1", SHORT, "--set", "seed=2")
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert (cfg["seed"], cfg["world"]["steps"]) == (2, 400)  # the last one wins


def test_a_bad_override_creates_no_run_dir(runs_root):
    with pytest.raises(KeyError):
        run.main(["--config", str(BASE), "--set", "sede=1"])
    assert not list(runs_root.glob("*"))


class Spy:
    """Records what it has been shown at the moment it makes each prediction."""

    def __init__(self):
        self.seen, self.at_prediction = [], []

    def step(self, obs):
        self.seen.append(obs.copy())
        self.at_prediction.append(len(self.seen))
        return np.full_like(obs, len(self.seen))


def test_no_target_is_seen_before_its_prediction_is_made():
    obs = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)
    spy = Spy()
    predicted = run.online(spy, obs)
    # when the model made prediction t it had seen steps 0..t, and step t+1 not yet
    assert spy.at_prediction == list(range(1, 21))
    assert predicted[:, 0].tolist() == list(range(1, 21))
    assert np.array_equal(np.array(spy.seen), obs)


def test_a_model_cannot_change_the_stream_or_its_past_predictions():
    class Vandal:
        def __init__(self):
            self.out = np.zeros(2, np.float32)

        def step(self, obs):
            self.out[:] = obs  # reuses one buffer for every prediction
            with pytest.raises(ValueError):
                obs[:] = 0
            return self.out

    obs = np.arange(8, dtype=np.float32).reshape(4, 2)
    assert np.array_equal(run.online(Vandal(), obs), np.arange(8).reshape(4, 2))


@pytest.mark.parametrize("model", ["persistence", "linear_ar", "oracle"])
def test_every_model_logs_windows_and_a_summary(runs_root, model):
    d = launch(runs_root, "--config", BASE, "--set", f"model={model}", SHORT, "eval.window=100")
    rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [100, 200, 300, 399]
    for r in rows:
        assert {"mse/retina", "oracle/retina", "persistence/retina"} <= set(r)
    summary = json.loads((d / "summary.json").read_text())
    assert summary["model"] == model and summary["skill/retina"] <= 1 + 1e-9
    if model != "linear_ar":
        assert all(r["mse/retina"] == r[f"{model}/retina"] for r in rows)


def test_unknown_model_is_refused(runs_root):
    with pytest.raises(ValueError, match="nonsense"):
        launch(runs_root, "--config", BASE, "--set", "model=nonsense", SHORT)
