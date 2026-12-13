"""Guards for every test: small CPU thread count, and no test ever writes to the real runs folder."""

from __future__ import annotations

import os

import pytest
import torch


def pytest_configure(config):
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # tiny tensors gain nothing from more


@pytest.fixture(autouse=True)
def runs_root(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    monkeypatch.setenv("BASIC_UNITS_RUNS", str(root))
    return root
