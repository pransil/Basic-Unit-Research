"""Reproducibility: seeding, and the metadata that ties a run to its code."""

from __future__ import annotations

import importlib.metadata
import platform
import random
import subprocess

import numpy as np
import torch

from basic_units.utils.runs import REPO

LIBRARIES = ("torch", "numpy", "pyyaml")


def seed_everything(seed: int) -> None:
    """Seed the global RNGs of python, numpy and torch. Code that needs its own stream (the world)
    should still take an explicit np.random.Generator; this is the safety net."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _git(*args: str) -> str:
    """Output of a git command in this repo, whatever folder the run was started from."""
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True, timeout=10
    ).stdout.strip()


def run_metadata() -> dict:
    """Code version and environment. `dirty` means uncommitted changes, so `sha` alone will not
    reproduce the run. No user, host or folder names: this repo is public."""
    return {
        "git": {
            "sha": _git("rev-parse", "HEAD"),
            "branch": _git("branch", "--show-current"),
            "dirty": bool(_git("status", "--porcelain")),
        },
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "libraries": {name: importlib.metadata.version(name) for name in LIBRARIES},
    }
