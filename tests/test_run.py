"""The entry point: a run dir that is enough to reproduce the run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from basic_units import run
from basic_units.utils.config import load_config
from basic_units.world.generator import generate
from basic_units.world.motifs import BLINK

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
    assert {p.name for p in d.iterdir()} == {"config.yaml", "meta.json", "metrics.jsonl"}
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


def test_metrics_describe_the_stream_that_was_generated(runs_root):
    d = launch(runs_root, "--config", BASE, "--set", "seed=3", "world.steps=5000")
    (row,) = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()]
    s = generate(load_config(BASE, ["world.steps=5000"])["world"], seed=3)
    assert row["step"] == 5000 and row["onsets/one_off"] == 1
    assert row["onsets/blink"] == int(((s.motif == BLINK) & (s.step == 0)).sum()) > 0
    for group in ("retina", "lamps", "noise"):
        assert 0 < row[f"mse/oracle/{group}"] < row[f"mse/persistence/{group}"]
