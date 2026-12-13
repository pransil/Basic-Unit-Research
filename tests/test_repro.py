"""Seeding, and the metadata that ties a run to its code."""

from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from basic_units.utils.repro import run_metadata, seed_everything

REPO = Path(__file__).parents[1]


def draw():
    return random.random(), np.random.rand(3).tolist(), torch.randn(3).tolist()


def test_same_seed_gives_same_numbers_in_every_library():
    seed_everything(123)
    first = draw()
    seed_everything(123)
    assert draw() == first


def test_different_seeds_differ_in_every_library():
    seed_everything(1)
    first = draw()
    seed_everything(2)
    assert all(a != b for a, b in zip(first, draw(), strict=True))


def test_metadata_records_this_repos_sha_from_any_folder(tmp_path, monkeypatch):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    monkeypatch.chdir(tmp_path)  # a run started elsewhere must still name this repo's commit
    git = run_metadata()["git"]
    assert git["sha"] == head and len(head) == 40
    assert isinstance(git["dirty"], bool)


def test_metadata_records_installed_library_versions():
    libs = run_metadata()["libraries"]
    assert set(libs) == {"torch", "numpy", "pyyaml"}
    assert torch.__version__.startswith(libs["torch"]) and libs["numpy"] == np.__version__


def test_metadata_holds_no_user_or_host_name():
    """The repo is public and run metadata gets pasted into experiment notes."""
    text = str(run_metadata())
    assert str(Path.home()) not in text and os.uname().nodename not in text
