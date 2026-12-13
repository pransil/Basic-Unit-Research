"""Learning when: delays that are part sequential pattern, part chance, at four time scales.

    uv run python experiments/2026-12-13-delays.py tools     which tool learns which kind of delay, and how fast
    uv run python experiments/2026-12-13-delays.py scales    what knowing "when" is worth, per event and per step
    uv run python experiments/2026-12-13-delays.py stream    the same against units that run step by step

Results and conclusions: experiments/2026-12-13-delays.md.
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from basic_units import models
from basic_units.units.timer import Timer
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.delays import draw

SPREAD = 0.3
MEANS = (3, 30, 300, 3000)
TIMERS = {
    "mean only": ("stack", ("mean",)),
    "linear only": ("stack", ("linear",)),
    "mixture": ("mix", ("mean", "linear")),
    "stack": ("stack", ("mean", "linear")),
    "greedy": ("greedy", ("mean", "linear")),
}


def tools(repeats: int = 300) -> list[dict]:
    """Excess error on the log delay, by event: 0 = only chance is left, 1 = the whole spread."""
    spans = {
        "3-5": (3, 6),
        "6-10": (6, 11),
        "11-20": (11, 21),
        "21-50": (21, 51),
        "51-200": (51, 201),
    }
    rows = []
    for share in (0.0, 0.25, 0.5, 0.75, 0.95):
        for name, (structure, use) in TIMERS.items():
            square = np.zeros((repeats, 200))
            for r in range(repeats):
                d = draw(300, SPREAD, share, 200, np.random.default_rng([r, int(100 * share)]))
                timer = Timer(structure, use)
                for i, delay in enumerate(d.steps):
                    if i:
                        off = math.log(timer.expects()[0]) - d.expected[i]
                        square[r, i] = off**2  # error beyond what is chance
                    timer.learn(int(delay))
            rows.append({"pattern": share, "tool": name})
            for span, (a, b) in spans.items():
                rows[-1][span] = float(square[:, a - 1 : b - 1].mean() / SPREAD**2)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()})
    return rows


def scales(repeats: int = 100) -> list[dict]:
    """Events 21 to 100. Bits: how much less the timing surprises than for someone who knows only
    the mean rate. Per step: the share of the squared error on the effect channel that the timer
    removes, compared with always predicting that mean rate."""
    rows = []
    for mean in MEANS:
        saved, error, naive, misses = [], 0.0, 0.0, []
        for r in range(repeats):
            d = draw(mean, SPREAD, 0.5, 100, np.random.default_rng(r))
            timer, rate = Timer("greedy"), 1 / mean
            for i, delay in enumerate(d.steps):
                if i >= 20:
                    memoryless = -math.log2(rate * (1 - rate) ** (delay - 1))
                    saved.append(memoryless - timer.surprise(int(delay)))
                    hazard = np.array([timer.hazard(k) for k in range(delay)])
                    flash = np.zeros(delay)
                    flash[-1] = 1
                    error += ((flash - hazard) ** 2).sum()
                    naive += ((flash - rate) ** 2).sum()
                    misses.append(abs(timer.expects()[0] - delay) / delay)
                timer.learn(int(delay))
        rows.append(
            {"mean": mean, "bits_saved_per_event": float(np.mean(saved))}
            | {"share_of_step_error_removed": 1 - error / naive}
            | {"median_miss": float(np.median(misses))}
        )
        print({k: round(v, 3) for k, v in rows[-1].items()})
    return rows


def world(steps: int, seed: int) -> np.ndarray:
    """Four objects, one per time scale. Channel 2i is the cue of object i, 2i + 1 its effect."""
    rng = np.random.default_rng(seed)
    out = np.zeros((steps, 2 * len(MEANS)), np.float32)
    for i, mean in enumerate(MEANS):
        delays, t = draw(mean, SPREAD, 0.5, steps // mean + 1, rng).steps, 0
        for delay in delays:
            t += 2 + int(rng.integers(mean // 2, 2 * mean))
            if t + delay >= steps:
                break
            out[t, 2 * i], out[t + delay, 2 * i + 1] = 1, 1
            t += delay
    return out


def one_stream(seed: int) -> dict:
    """Share of the error on each effect channel that is removed in the second half, against
    predicting the channel's mean."""
    torch.set_num_threads(1)
    obs = world(50000, seed)
    half, n, effects = len(obs) // 2, obs.shape[1], range(1, obs.shape[1], 2)
    predictions = {}
    for name, changes in {
        "linear, 8 steps": ["model=mix", "levels.use=[linear]"],
        "slow unit": ["model=M0"],
        "slow unit, time constants to 1,000": ["model=M0", "slow.tau_init=[1.1,1000]"],
        "slow unit, the same, looking back 64": [
            "model=M0",
            "slow.tau_init=[1.1,1000]",
            "slow.window=64",
        ],
    }.items():
        cfg = load_config("configs/plus_p.yaml", ["precision.power=0", *changes])
        seed_everything(seed)
        model = models.build(cfg["model"], cfg, n)
        predictions[name] = np.stack([model.step(o) for o in obs])
    timed = np.zeros_like(obs)
    for c in effects:
        timer, since = Timer("greedy"), None
        for t, o in enumerate(obs):
            if o[c - 1]:
                since = t
            elif o[c] and since is not None:
                timer.learn(t - since)
                since = None
            if since is not None and timer.expects():
                timed[t, c] = timer.hazard(t - since)
    predictions["timer"] = timed
    out = {}
    for name, p in predictions.items():
        square = (p[half:-1] - obs[half + 1 :]) ** 2
        for c, mean in zip(effects, MEANS, strict=True):
            out[f"{name} @ {mean}"] = float(1 - square[:, c].mean() / obs[half + 1 :, c].var())
    return out


def stream() -> list[dict]:
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(one_stream, range(10)))
    for key in rows[0]:
        values = [r[key] for r in rows if np.isfinite(r[key])]
        print(f"{key:48} {np.mean(values):7.3f} ± {np.std(values, ddof=1):.3f}")
    return rows


if __name__ == "__main__":
    what = sys.argv[1]
    rows = {"tools": tools, "scales": scales, "stream": stream}[what]()
    out = new_run_dir(f"delays-{what}", 0)
    (out / "results.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(out)
