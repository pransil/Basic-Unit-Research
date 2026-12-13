"""Run dirs outside git, and the metrics.jsonl log."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from basic_units.utils import runs


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------- run dirs


def test_tests_never_use_the_real_runs_folder(tmp_path):
    assert runs.runs_root().is_relative_to(tmp_path)


def test_default_root_is_outside_the_repo(monkeypatch):
    monkeypatch.delenv("BASIC_UNITS_RUNS")
    root = runs.runs_root()
    assert root.parts[-3:] == ("devel", "basic-units", "runs")
    assert not root.is_relative_to(runs.REPO)


def test_run_dirs_are_unique_and_named_for_config_and_seed():
    a, b = runs.new_run_dir("exp", seed=3), runs.new_run_dir("exp", seed=3)
    assert a != b and a.is_dir() and b.is_dir()
    assert "-exp-s3-" in a.name


def test_run_name_cannot_escape_the_runs_folder():
    run = runs.new_run_dir("../../x y", seed=0)
    assert run.parent == runs.runs_root()


# ---------------------------------------------------------------- metrics.jsonl


def test_log_writes_one_json_object_per_step(tmp_path):
    with runs.MetricsLog(tmp_path / "m.jsonl") as log:
        log.write(0, mse=0.5, part="train")
        log.write(1, mse=0.25)
    assert read(tmp_path / "m.jsonl") == [
        {"step": 0, "mse": 0.5, "part": "train"},
        {"step": 1, "mse": 0.25},
    ]


def test_log_accepts_torch_and_numpy_values(tmp_path):
    with runs.MetricsLog(tmp_path / "m.jsonl") as log:
        log.write(0, a=torch.tensor(1.5), b=np.float32(2.5), c=np.arange(2), d=torch.ones(2))
    assert read(tmp_path / "m.jsonl") == [{"step": 0, "a": 1.5, "b": 2.5, "c": [0, 1], "d": [1, 1]}]


def test_log_keeps_a_diverged_loss_visible(tmp_path):
    with runs.MetricsLog(tmp_path / "m.jsonl") as log:
        log.write(0, mse=float("nan"))
    assert math.isnan(read(tmp_path / "m.jsonl")[0]["mse"])


def test_rows_are_readable_before_the_log_is_closed(tmp_path):
    """A crashed or killed run keeps every row it logged."""
    log = runs.MetricsLog(tmp_path / "m.jsonl")
    log.write(0, mse=1.0)
    assert len(read(tmp_path / "m.jsonl")) == 1
    log.close()


def test_log_never_appends_to_another_runs_file(tmp_path):
    (tmp_path / "m.jsonl").write_text("old\n")
    with pytest.raises(FileExistsError):
        runs.MetricsLog(tmp_path / "m.jsonl")
