"""Architecture review P1 pilot: trust scored by each tool's own predictive distribution.

    uv run --no-sync python experiments/2026-12-16-scored-trust.py <world> <first seed> <seeds> \
        "<name>: <overrides>" ...

Worlds and designs as in experiments/2026-12-14-units-in-router.py. Besides excess error per group,
it scores the first round's predictive distribution (the mixture of every tool's own distribution,
weighted as the router weighted their means), as trust.py's "cells" scoring sees it:

bits/<group>      mean code length per channel and step, second half (density bits on channels with
                  many values, so only differences between designs mean anything there)
bits/effects-oracle   the same for the world's oracle chance on the effect channels
calib/effects/*   on the effect channels: mean predicted chance of a flash against how often one
                  came, in bins of the predicted chance
tool bits/effects/<tool>   each tool alone on the effect channels
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml

from basic_units import models
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.generator import generate

HERE = Path(__file__).parent
WORKERS = 4
BINS = (0.0, 0.01, 0.05, 0.2, 1.01)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


router = _load("2026-12-14-units-in-router")
combined = router.combined


def groups_of(stream) -> dict[str, list[int]]:
    out = {g: list(range(s.start, s.stop)) for g, s in stream.groups.items()}
    for label, prefix in router.EVENT_GROUPS.items():
        cs = [
            c
            for g, s in stream.groups.items()
            if g.startswith(prefix)
            for c in range(s.start, s.stop)
        ]
        if cs:
            out[label] = cs
    return out


def run(job: tuple[str, str, str, int]) -> dict:
    name, overrides, world, seed = job
    torch.set_num_threads(1)
    cfg = router.config(overrides, world)
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    first = router.first_round(model)
    control, names = first.control, list(first.names)
    n, n_obs = stream.obs.shape
    half = n // 2
    predicted = np.zeros((n, n_obs))
    nats = np.zeros(n_obs)  # mixture, second half
    tool_nats = np.zeros((len(names), n_obs))
    chances, total = [], np.zeros((len(names), n_obs))
    weights = None
    began = time.perf_counter()
    for t, obs in enumerate(stream.obs):
        predicted[t] = model.step(obs)
        if weights is not None and t > half:  # control.logp scores the prediction made at t - 1
            w = weights * control.cover
            w = w / w.sum(0)
            nats -= np.log((w * np.exp(control.logp)).sum(0) + 1e-300)
            tool_nats -= np.where(control.cover, control.logp, 0.0)
            chances.append((w * np.nan_to_num(control.top)).sum(0))
        weights = first.weights.copy()
        if t >= half:
            total += first.weights
    steps = n - half - 1
    out = {"design": name, "world": world, "seed": seed}
    out["ms per step"] = 1000 * (time.perf_counter() - began) / n
    out |= combined.scores_of(predicted, stream) | router.event_scores(predicted, stream)
    if "shift_free" in stream.groups:
        out |= router.where_the_error_goes(predicted, stream)
    bits = nats / steps / np.log(2)
    for g, cs in groups_of(stream).items():
        out[f"bits/{g}"] = float(bits[cs].mean())
    if "effects" in groups_of(stream):
        cs = groups_of(stream)["effects"]
        y = stream.obs[half + 1 :, cs] > 0.5
        oracle = stream.oracle[half:-1, cs]
        out["bits/effects-oracle"] = float(
            -np.log2(np.where(y, oracle, 1 - oracle).clip(1e-12)).mean()
        )
        for k, tool in enumerate(names):
            if control.cover[k, cs].all():
                out[f"tool bits/effects/{tool}"] = float(
                    tool_nats[k, cs].mean() / steps / np.log(2)
                )
        p = np.array(chances)[:, cs]
        for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
            at = (p >= lo) & (p < hi)
            out[f"calib/effects/{lo}-{hi} predicted"] = float(p[at].mean()) if at.any() else np.nan
            out[f"calib/effects/{lo}-{hi} came"] = float(y[at].mean()) if at.any() else np.nan
            out[f"calib/effects/{lo}-{hi} share"] = float(at.mean())
    return out | router.group_weights(total / (n - half), names, stream)


def main(world: str, first: int, seeds: int, designs: list[str]) -> None:
    parsed = [tuple(part.strip() for part in d.split(":", 1)) for d in designs]
    jobs = [(n, o, world, s) for n, o in parsed for s in range(first, first + seeds)]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(run, jobs))
    router.show(rows)
    out = new_run_dir(f"scored-trust-{world.split(':')[0]}", first)
    resolved = {n: router.config(o, world) for n, o in parsed}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (out / "results.json").write_text(
        json.dumps({"world": world, "designs": parsed, "rows": rows}, indent=1)
    )
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
