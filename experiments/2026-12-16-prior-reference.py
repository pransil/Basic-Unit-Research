"""Reference predictions for the pretrained-prior pilot: the router (configs/units.yaml) and the
online LSTM of the baseline panel, on the shift world, saved whole so any window can be scored.

    uv run --no-sync python experiments/2026-12-16-prior-reference.py <out dir> <first seed> <seeds>
"""

from __future__ import annotations

import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(job):
    system, seed, out = job
    from basic_units import models
    from basic_units.baselines import OnlineRNN
    from basic_units.utils.repro import seed_everything
    from basic_units.world.generator import generate

    torch.set_num_threads(1)
    uir = _load("2026-12-14-units-in-router")
    cfg = uir.config("config=configs/units.yaml", "shift")
    stream = generate(cfg["world"], seed)
    n, n_obs = stream.obs.shape
    seed_everything(seed)
    if system == "router":
        model = models.build(cfg["model"], cfg, n_obs)
    else:
        model = OnlineRNN(n_obs, kind="lstm", hidden=128, window=16, lr=3e-4, seed=seed)
    pred = np.zeros((n, n_obs), dtype=np.float32)
    began = time.perf_counter()
    for t, obs in enumerate(stream.obs):
        pred[t] = model.step(obs)
    ms = 1000 * (time.perf_counter() - began) / n
    np.save(Path(out) / f"{system}-s{seed}.npy", pred)
    return system, seed, ms


if __name__ == "__main__":
    out, first, seeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, seed, out) for s in ("router", "lstm") for seed in range(first, first + seeds)]
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        for r in pool.map(run, jobs):
            print(*r, flush=True)
