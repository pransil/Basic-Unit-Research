"""What a summary score cannot show about mixture, stack and greedy.

    uv run python experiments/2026-12-13-mixture-vs-stack.py detail [seeds]   rule changes, doubt, and losing a level
    uv run python experiments/2026-12-13-mixture-vs-stack.py effort [seeds]   the price of compute, and importance

The main scores come from basic_units.sweep. Results and conclusions, with the commands:
experiments/2026-12-13-mixture-vs-stack.md.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from basic_units import eval as ev
from basic_units import models
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.extra import CONTEXT
from basic_units.world.generator import Stream, generate

LEVELS = ["persistence", "mean", "linear", "full"]
COMMON = ["precision.power=0", "levels.use=[persistence,mean,linear,full]"]
RECORD = ["levels.taus=[100]", "levels.temp=0.03"]
MODELS = {"mix": RECORD, "stack": RECORD, "greedy": []}
MODELS |= {f"{m}_learned": [] for m in ("mix", "stack", "greedy")}
FIRST_SEED, REMOVED_AT = 400, 40000


def start(model: str, seed: int, overrides: list[str]) -> tuple:
    torch.set_num_threads(1)
    cfg = load_config("configs/levels.yaml", [f"model={model}", *COMMON, *overrides])
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    return models.build(model, cfg, stream.obs.shape[1]), stream


def channels(stream: Stream) -> dict[str, list[int]]:
    """Channels by what they ask for. The two noise channels that get repeated are left out."""
    lamps, noise = stream.groups["lamps"].start, stream.groups["noise"]
    out = {"retina": range(stream.groups["retina"].stop), "lamp0": [lamps], "lamp1": [lamps + 1]}
    out["noise"] = range(noise.start + 2, noise.stop)
    out |= {k: [stream.groups[k].start] for k in ("steady", "drift", "echo", "regime")}
    return {k: list(v) for k, v in out.items()}


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Chance that a labelled row scores above an unlabelled one; ties count half."""
    _, group, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[group]
    yes = label.sum()
    return float((rank[label].sum() - yes * (yes + 1) / 2) / (yes * (len(label) - yes)))


def detail_of(job: tuple[str, int, bool]) -> dict:
    """One run. With `remove`, the linear level is taken away at step 40,000."""
    name, seed, remove = job
    model, stream = start(name, seed, MODELS[name])
    n, half = len(stream.obs), len(stream.obs) // 2
    predicted, doubt, usual = (np.zeros_like(stream.obs) for _ in range(3))
    weights = np.zeros((n, len(LEVELS), stream.obs.shape[1]), np.float16)
    for t, obs in enumerate(stream.obs):
        if remove and t == REMOVED_AT:
            model.switch_off(LEVELS.index("linear"))
        predicted[t], doubt[t] = model.step(obs), model.doubt()
        usual[t], weights[t] = model._usual.value(), model.weights
    error, groups = (predicted[:-1] - stream.obs[1:]) ** 2, channels(stream)
    out = {"model": name, "seed": seed, "removed": remove}
    for group, cs in groups.items():
        for low, high in ((0, 500), (500, 2000), (2000, 8000)):
            rows = error[REMOVED_AT + low : REMOVED_AT + high]
            out[f"after/{group}/{low}-{high}"] = float(rows[:, cs].mean())
    if remove:
        return out

    for group, cs in groups.items():
        scores = {"doubt": [], "usual": []}
        for c in cs:
            late = error[half:, c]
            large = late > max(np.quantile(late, 0.95), 1e-4)
            if 20 < large.sum() < len(late) - 20:
                scores["doubt"].append(auroc(doubt[half:-1, c], large))
                scores["usual"].append(auroc(usual[half:-1, c], large))
        out |= {f"foresees/{k}/{group}": float(np.mean(v)) for k, v in scores.items() if v}
        out[f"doubt_share/{group}"] = float(doubt[half:, cs].mean() / usual[half:, cs].mean())
        for k, level in enumerate(LEVELS):
            out[f"weight/{level}/{group}"] = float(weights[half:, k][:, cs].mean(dtype=float))
    for k, level in enumerate(LEVELS):
        out[f"unused/{level}"] = float((weights[half:, k].max(1) < 0.05).mean())
    c, needed = groups["regime"][0], stream.needed["regime"]
    for name, busy in (("to_echo", True), ("to_hold", False)):
        switches = np.flatnonzero(np.diff(needed)) + 1
        at = [t for t in switches if (needed[t] == CONTEXT) == busy and 15000 < t < n - 3000]
        for low, high in ((0, 100), (100, 500), (500, 1500), (1500, 3000)):
            for what, values in (("error", error), ("doubt", doubt)):
                key = f"switch/{name}/{what}/{low}-{high}"
                out[key] = float(np.mean([values[t + low : t + high, c].mean() for t in at]))
    return out


def effort_of(job: tuple[float, float, int]) -> dict:
    """Greedy at a price of compute, with one channel (echo) more important than the rest."""
    price, importance, seed = job
    echo, weights = 29, [1.0] * 31
    weights[echo] = importance
    model, stream = start("greedy", seed, [f"levels.lam={price}", f"levels.importance={weights}"])
    assert stream.groups["echo"].start == echo and len(weights) == stream.obs.shape[1]
    predicted, used = np.empty_like(stream.obs), []
    for t, obs in enumerate(stream.obs):
        predicted[t] = model.step(obs)
        if t >= len(stream.obs) // 2 and t % 50 == 0:
            used.append(model.control.used.copy())
    used, scores = np.mean(used, axis=0), ev.summary(predicted, stream)
    out = {"price": price, "importance": importance, "seed": seed}
    # Not the number of tools: at a high price a channel takes two nearly free ones before a dearer one.
    for group in ("retina", "lamps", "echo", "regime"):
        out[f"uses_slow_unit/{group}"] = float(used[-1][stream.groups[group]].mean())
        out[f"excess/{group}"] = scores[f"late/excess/{group}"]
    return out | {"excess/mean": scores["late/excess/mean"]}


def main(what: str, seeds: int) -> None:
    span = range(FIRST_SEED, FIRST_SEED + seeds)
    if what == "detail":
        work, jobs = detail_of, [(m, s, r) for m in MODELS for r in (False, True) for s in span]
        key = ("model", "removed")
    else:
        prices = [(0, 1), (1, 1), (2, 1), (4, 1), (4, 10), (8, 1), (8, 10)]
        work, jobs = effort_of, [(p, i, s) for p, i in prices for s in span]
        key = ("price", "importance")
    with ProcessPoolExecutor(9, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(work, jobs))
    for group in dict.fromkeys(tuple(r[k] for k in key) for r in rows):
        mine = [r for r in rows if tuple(r[k] for k in key) == group]
        print(group)
        for k in mine[0]:
            if k not in (*key, "seed"):
                values = [r[k] for r in mine if k in r]
                print(f"    {k:40} {np.mean(values):9.4f} ± {np.std(values):.4f}")
    out = new_run_dir(f"levels-{what}", FIRST_SEED)
    (out / "results.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
