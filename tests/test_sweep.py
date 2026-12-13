"""Sweeps: every setting on every seed, then mean and spread over the seeds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from basic_units import sweep

BASE = str(Path(__file__).parents[1] / "configs" / "base.yaml")


def test_grid_covers_every_combination():
    assert sweep.grid(["a.b=1,2", "c=x,y"]) == [
        ["a.b=1", "c=x"],
        ["a.b=1", "c=y"],
        ["a.b=2", "c=x"],
        ["a.b=2", "c=y"],
    ]
    assert sweep.grid([]) == [[]]


def test_grid_keeps_lists_together():
    assert sweep.grid(["w=[1,2],[3,4]"]) == [["w=[1,2]"], ["w=[3,4]"]]


def test_mean_and_sample_sd_ignore_seeds_without_a_score():
    stats = sweep.aggregate([{"m": 1.0}, {"m": 3.0}, {"m": float("nan")}, {}])
    assert stats == {"m": {"mean": 2.0, "sd": pytest.approx(2**0.5), "n": 2}}


def test_sweep_runs_each_setting_on_each_seed(runs_root, capsys):
    argv = ["--config", BASE, "--seeds", "2", "--jobs", "1", "--vary", "model=persistence,oracle"]
    assert sweep.main([*argv, "--set", "world.steps=3000"]) == 0
    (out,) = runs_root.glob("*sweep*")
    results = json.loads((out / "results.json").read_text())
    assert [r["label"] for r in results] == ["base model=persistence", "base model=oracle"]
    for r in results:
        assert len(r["runs"]) == 2
        summaries = [json.loads((runs_root / d / "summary.json").read_text()) for d in r["runs"]]
        assert [s["seed"] for s in summaries] == [0, 1]
        mean = sum(s["mse/retina"] for s in summaries) / 2
        assert r["stats"]["mse/retina"]["mean"] == pytest.approx(mean)
    printed = capsys.readouterr().out
    assert "base model=oracle" in printed and "skill/retina" in printed


def test_first_seed_shifts_the_seeds(runs_root, capsys):
    argv = ["--config", BASE, "--seeds", "2", "--first-seed", "100", "--jobs", "1"]
    assert sweep.main([*argv, "--set", "world.steps=400"]) == 0
    results = json.loads(next(runs_root.glob("*sweep*/results.json")).read_text())
    seeds = [
        json.loads((runs_root / d / "meta.json").read_text())["seed"] for d in results[0]["runs"]
    ]
    assert seeds == [100, 101]
