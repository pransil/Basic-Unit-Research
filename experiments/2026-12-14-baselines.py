"""The router against external baselines, on our own worlds, as a panel to rerun.

    uv run python experiments/2026-12-14-baselines.py panel [worlds] [first seed] [seeds]
    uv run python experiments/2026-12-14-baselines.py tune  <system>

panel   every system in SYSTEMS on every world (default: shift events levels phase1) and seeds
        (default 500 to 504). A baseline's result is cached under <runs>/baseline-cache/, keyed by
        the world's resolved config, the seed, the system's settings and the source of the files
        it runs, so only the router runs again unless one of those changes.
tune    a small grid for one baseline's settings on seed 0 of the shift world, 20,000 steps. The
        panel's seeds are never used to choose settings.

Systems (settings in SYSTEMS):

router        the full system of configs/units.yaml (PR 13). Its run also records every tool of
              the first round, from which come three bounds known only in hindsight, per channel:
  hindsight   the best single tool of the first round
  switch k    the best sequence of first-round tools with at most k switches (k = 10, 100)
              Picking the best tool on every step is left out: with the target known it beats the
              oracle on noise, so it bounds nothing.
fixed share   the same eleven tools, mixed by Fixed Share: no hidden states, signals, learned gate,
              second round or fast unit
rls forget    recursive least squares on the last 4 observations of all channels, forgetting
rls           the same without forgetting (the LinearAR of SPEC §7.1)
kalman        local level and trend per channel
gru, lstm     trained online by truncated BPTT
persistence   SPEC §7.1

Scores are those of the units-in-router script: excess error per channel group (0 = the oracle,
1 = the mean), the event channels, and on the shifting channels the error above the oracle's by
steps since a change. Results: experiments/2026-12-14-baselines.md.
"""

from __future__ import annotations

import hashlib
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

from basic_units import eval as ev
from basic_units import models
from basic_units.baselines import Kalman, OnlineRNN, best_switching, build_fixed_share
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import REPO, new_run_dir, runs_root
from basic_units.world.generator import Stream, generate

HERE = Path(__file__).parent
WORKERS = 4
SWITCHES = (10, 100)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


uir = _load("2026-12-14-units-in-router")  # config(), event_scores, where the error goes
combined = uir.combined  # scores_of, after_changes

# Settings chosen by `tune` on seed 0 of the shift world (see the write-up).
SYSTEMS = {
    "router": {},
    "fixed share": {"eta": 0.5, "alpha": 0.001},
    "rls forget": {"order": 4, "ridge": 1.0, "forget": 0.99},
    "rls": {"order": 4, "ridge": 1.0, "forget": 1.0},
    "kalman": {"q_level": 0.001, "q_trend": 0.0},
    "gru": {"hidden": 128, "window": 16, "lr": 3e-4},
    "lstm": {"hidden": 128, "window": 16, "lr": 3e-4},
    "persistence": {},
}
GRIDS = {
    "fixed share": [{"eta": e, "alpha": a} for e in (0.1, 0.5, 2.0) for a in (0.001, 0.01, 0.05)],
    "rls forget": [{"order": 4, "ridge": 1.0, "forget": f} for f in (0.99, 0.995, 0.999, 0.9995)],
    "kalman": [
        {"q_level": q, "q_trend": t} for q in (0.001, 0.01, 0.1, 1.0) for t in (0.0, 1e-4, 1e-2)
    ],
    "gru": [{"hidden": h, "window": 16, "lr": lr} for h in (32, 64) for lr in (3e-4, 1e-3, 3e-3)]
    + [{"hidden": 64, "window": 16, "lr": 1e-4}, {"hidden": 128, "window": 16, "lr": 3e-4}],
    "lstm": [{"hidden": h, "window": 16, "lr": lr} for h in (32, 64) for lr in (3e-4, 1e-3, 3e-3)]
    + [{"hidden": 64, "window": 16, "lr": 1e-4}, {"hidden": 128, "window": 16, "lr": 3e-4}],
}
SOURCES = ("basic_units/baselines.py", "basic_units/eval.py", "basic_units/levels.py")


def make(system: str, settings: dict, cfg: dict, n_obs: int, seed: int):
    if system == "fixed share":
        return build_fixed_share(cfg, n_obs, **settings)
    if system.startswith("rls"):
        return ev.LinearAR(n_obs, **settings)
    if system == "kalman":
        return Kalman(n_obs, **settings, tool=True)
    if system in ("gru", "lstm"):
        return OnlineRNN(n_obs, kind=system, **settings, seed=seed)
    if system == "persistence":
        return ev.Persistence()
    raise ValueError(f"unknown system {system!r}")


def scores(predicted: np.ndarray, stream: Stream) -> dict[str, float]:
    out = combined.scores_of(predicted, stream) | uir.event_scores(predicted, stream)
    if "shift_free" in stream.groups:
        out |= combined.after_changes(predicted, stream)
    return out


def cache_key(system: str, settings: dict, cfg: dict, seed: int) -> str:
    code = b"".join((REPO / s).read_bytes() for s in SOURCES)
    blob = json.dumps([system, settings, cfg, seed], sort_keys=True, default=str).encode()
    return hashlib.sha1(blob + code).hexdigest()[:16]


# ---------------------------------------------------------------- one run


def bounds(parts: np.ndarray, cover: np.ndarray, stream: Stream) -> dict:
    """Predictions of the best first-round tool sequences, per channel, in the second half. The
    first half is left at 0: only `late/` scores are read."""
    n, half = len(stream.obs), len(stream.obs) // 2
    rows = np.arange(half, n - 1)
    target = stream.obs[half + 1 :]
    out = {k: np.zeros_like(stream.obs) for k in ("hindsight", *(f"switch {k}" for k in SWITCHES))}
    for c in range(stream.obs.shape[1]):
        cost = (parts[rows, :, c] - target[:, c, None]) ** 2
        for label, k in (("hindsight", 0), *((f"switch {k}", k) for k in SWITCHES)):
            _, path = best_switching(cost, k, cover[:, c])
            out[label][rows, c] = parts[rows, path, c]
    return out


def run(job: tuple[str, str, int, dict]) -> list[dict]:
    system, world, seed, settings = job
    torch.set_num_threads(1)
    cfg = uir.config("config=configs/units.yaml", world)
    stream = generate(cfg["world"], seed)
    n, n_obs = stream.obs.shape
    head = {"world": world, "seed": seed}
    cache = runs_root() / "baseline-cache" / f"{cache_key(system, settings, cfg, seed)}.json"
    if system != "router" and cache.exists():
        return [json.loads(cache.read_text())]
    seed_everything(seed)
    if system == "router":
        model = models.build(cfg["model"], cfg, n_obs)
        first = uir.first_round(model)
        parts = np.zeros((n, len(first.names), n_obs))
    else:
        model = make(system, settings, cfg, n_obs, seed)
    predicted = np.zeros((n, n_obs))
    began = time.perf_counter()
    for t, obs in enumerate(stream.obs):
        predicted[t] = model.step(obs)
        if system == "router":
            parts[t] = first.parts
    ms = 1000 * (time.perf_counter() - began) / n
    cost = getattr(model, "params", None)
    row = {"system": system, **head, "ms per step": ms, "params": cost} | scores(predicted, stream)
    if system != "router":
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(row))
        return [row]
    found = bounds(parts, first.cover, stream)
    extra = [{"system": f"bound: {k}", **head} | scores(p, stream) for k, p in found.items()]
    return [row, *extra]


# ---------------------------------------------------------------- tables


def show(rows: list[dict], keys: list[str] | None = None) -> None:
    systems = list(dict.fromkeys(r["system"] for r in rows))
    keys = keys or list(
        dict.fromkeys(k for r in rows for k in r if k not in ("system", "world", "seed"))
    )
    print(f"{'':40}", " ".join(f"{s[:12]:>12}" for s in systems))
    for k in keys:
        cells = []
        for s in systems:
            vals = [r[k] for r in rows if r["system"] == s and r.get(k) is not None]
            cells.append(f"{np.nanmean(vals):12.4f}" if vals else " " * 12)
        print(f"{k[:40]:40}", " ".join(cells))


def panel(worlds: list[str], first: int, seeds: int) -> None:
    seeds_ = range(first, first + seeds)
    jobs = [(s, w, seed, v) for w in worlds for s, v in SYSTEMS.items() for seed in seeds_]
    jobs.sort(key=lambda j: j[0] != "router")  # the slowest first
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        rows = [r for batch in pool.map(run, jobs) for r in batch]
    out = new_run_dir("baselines-panel", first)
    (out / "results.json").write_text(json.dumps({"systems": SYSTEMS, "rows": rows}, indent=1))
    resolved = {w: uir.config("config=configs/units.yaml", w) for w in worlds}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    for w in worlds:
        print(f"\n== {w}")
        show([r for r in rows if r["world"] == w])
    print(out)


def tune(system: str) -> None:
    jobs = [(system, "shift", 0, s) for s in GRIDS[system]]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        rows = [r for batch in pool.map(_tune_one, jobs) for r in batch]
    for settings, r in zip(GRIDS[system], rows, strict=True):
        print(f"{json.dumps(settings):60} {r['late/excess/mean']:.4f} {r['ms per step']:.2f} ms")


def _tune_one(job) -> list[dict]:
    system, world, seed, settings = job
    torch.set_num_threads(1)
    cfg = uir.config("config=configs/units.yaml world.steps=20000", world)
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    model = make(system, settings, cfg, stream.obs.shape[1], seed)
    began = time.perf_counter()
    predicted = np.array([model.step(o) for o in stream.obs])
    ms = 1000 * (time.perf_counter() - began) / len(stream.obs)
    return [{"ms per step": ms} | scores(predicted, stream)]


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune(" ".join(sys.argv[2:]))
    else:
        worlds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(uir.WORLDS)
        first = int(sys.argv[3]) if len(sys.argv) > 3 else 500
        panel(worlds, first, int(sys.argv[4]) if len(sys.argv) > 4 else 5)
