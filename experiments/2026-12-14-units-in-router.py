"""The six new units as tools of the PR 9 router: does the whole beat the PR 9 design, and where?

    uv run python experiments/2026-12-14-units-in-router.py <world> <first seed> <seeds> \
        "<name>: <overrides>" ...

world   shift    the world of configs/shift.yaml (shifting channels and two signals)
        events   the same plus cues with delayed effects, decoys and a jumping level (world/events.py)
        levels   the world of configs/levels.yaml (no shifting channels)
        phase1   the world of phase 1 (no extra channels)
        shift:<key>=<value>;...   the shift world with world.extra.shift changed, e.g. shift:hold=100

Every design is a name and config overrides, as in experiments/2026-12-13-combined.py; the first may
be config=<file>. One pass per design and seed records everything at once:

scores    excess error per channel group in the second half (eval.summary), plus the effect, cue,
          decoy and jump channels, which eval leaves out
after     on the shifting channels: error above the oracle's by steps since the change, and the
          share of all that excess that falls in each window (where the error goes)
doubt     chance, mistake and doubt per group, and how well doubt ranks a mistake above bad luck
          after one of the largest 5% of errors (as in the PR 9 write-up)
pickup    on channels whose right tool changes: steps until the right tools hold half the weight
weights   mean weight of every tool of the first round per channel group, in the second half

Results: experiments/2026-12-14-units-in-router.md.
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
from basic_units.units.gate import RunningMean
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.extra import CONTEXT, LINEAR, MEAN, PERSISTENCE
from basic_units.world.generator import Stream, generate
from basic_units.world.shift import SHIFTING

HERE = Path(__file__).parent
EVENTS = {"means": [30, 300], "spread": 0.3, "omit": 0.3, "decoys": 2, "jump_every": 500}
EVENTS |= {"jump": 1.0, "jump_noise": 0.5}
WORLDS = {
    "shift": [],
    "events": [f"world.extra.events={json.dumps(EVENTS)}"],
    "levels": [],
    "phase1": [],
}
OFF = {  # extra channels taken out (a section cannot be overridden by null on the command line)
    "levels": ("shift",),
    "phase1": ("shift", "steady", "drift", "echo", "regime"),
}
PATTERN = ("sequence", "seeker", "linear", "full")
CROSS = 0.5
WORKERS = 4


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


combined = _load("2026-12-13-combined")  # after_changes, channels, ranks_above
pickup = _load("2026-12-14-pickup")  # SPANS of the weights


def world_overrides(world: str) -> list[str]:
    if world in WORLDS:
        return WORLDS[world]
    kind, _, changes = world.partition(":")
    if kind != "shift" or not changes:
        raise ValueError(f"unknown world {world!r}")
    return [f"world.extra.shift.{c}" for c in changes.split(";")]


def config(overrides: str, world: str) -> dict:
    changes = [o.replace("~", " ") for o in overrides.split()]
    path = "configs/shift.yaml"
    if changes and changes[0].startswith("config="):
        path = changes.pop(0).removeprefix("config=")
    cfg = load_config(path, [*changes, *world_overrides(world)])
    for key in OFF.get(world, ()):
        cfg["world"]["extra"][key] = None
    return cfg


def first_round(model):
    layer = getattr(model, "slow", model)  # inside the fast unit
    return getattr(layer, "first", layer)  # the first round


# ---------------------------------------------------------------- scores


EVENT_GROUPS = {"effects": "effect_", "cues": "cue_", "decoys": "decoy_", "jumps": "jumps"}


def event_scores(predicted: np.ndarray, stream: Stream) -> dict[str, float]:
    """Excess error over the oracle's, in units of the channels' variance, second half."""
    out, half = {}, len(stream.obs) // 2
    for label, prefix in EVENT_GROUPS.items():
        cs = [s.start for g, s in stream.groups.items() if g.startswith(prefix)]
        if not cs:
            continue
        mine = ((predicted[half:-1, cs] - stream.obs[half + 1 :, cs]) ** 2).mean(0)
        best = ((stream.oracle[half:-1, cs] - stream.obs[half + 1 :, cs]) ** 2).mean(0)
        spread = stream.obs[half + 1 :, cs].var(0)
        out[f"late/excess/{label}"] = float(np.mean((mine - best) / spread))
        out[f"late/ratio/{label}"] = float(np.mean(mine / best))
    if "effect_0" in stream.groups:
        for i in range(2):
            c = stream.groups[f"effect_{i}"].start
            mine = ((predicted[half:-1, c] - stream.obs[half + 1 :, c]) ** 2).mean()
            best = ((stream.oracle[half:-1, c] - stream.obs[half + 1 :, c]) ** 2).mean()
            out[f"late/excess/effect_{i}"] = float((mine - best) / stream.obs[half + 1 :, c].var())
    return out


def where_the_error_goes(predicted: np.ndarray, stream: Stream) -> dict[str, float]:
    """Share of the excess error on the shifting channels, second half, by steps since a change."""
    out, n = {}, len(stream.obs)
    windows = {"first step": (0, 1), "steps 2-12": (1, 12), "steps 13-25": (12, 25)}
    for name in SHIFTING:
        if name not in stream.groups:
            return {}
        c, needed = stream.groups[name].start, stream.needed[name]
        above = np.zeros(n)
        above[1:] = (predicted[:-1, c] - stream.oracle[:-1, c]) ** 2
        total = above[n // 2 :].sum()
        starts = np.flatnonzero(np.diff(needed)) + 2
        for kind, leads in (("to_sequence", True), ("to_chance", False)):
            at = [t for t in starts if (needed[t - 1] == LINEAR) == leads and n // 2 < t < n - 30]
            for label, (low, high) in windows.items():
                part = sum(above[t + low : t + high].sum() for t in at)
                out[f"share/{name}/{kind}/{label}"] = float(part / total)
    keys = {k.split("/", 2)[2] for k in out}
    return out | {
        f"share/all/{k}": float(np.mean([out[f"share/{s}/{k}"] for s in SHIFTING])) for k in keys
    }


# ---------------------------------------------------------------- weights


def right_tools(channel: str, names: list[str], bank: bool = False) -> dict[int, np.ndarray]:
    """For each value of `needed`, the tools that are right for it. As in the pick-up script, with
    the change detector also right while regime holds still (it predicts the level). With `bank`,
    the decay bank counts as right in the chance phase too: there it predicts about the mean."""
    pick = lambda wanted: np.array([n in wanted for n in names])  # noqa: E731
    if channel == "regime":
        return {PERSISTENCE: pick(("persistence", "change")), CONTEXT: pick(("full",))}
    return {LINEAR: pick(PATTERN), MEAN: pick(("mean", "bank") if bank else ("mean",))}


def group_weights(w: np.ndarray, names: list[str], stream: Stream) -> dict[str, float]:
    groups = {
        "retina": [stream.groups["retina"]],
        "lamps": [stream.groups["lamps"]],
        "noise": [stream.groups["noise"]],
        **{
            label: [s for g, s in stream.groups.items() if g.startswith(prefix)]
            for label, prefix in EVENT_GROUPS.items()
        },
        **{
            g: [stream.groups[g]]
            for g in ("steady", "drift", "echo", "regime", *SHIFTING)
            if g in stream.groups
        },
        "signals": [s for g, s in stream.groups.items() if g.startswith("signal_")],
    }
    out = {}
    for label, slices in groups.items():
        cs = [c for s in slices if s in stream.groups.values() for c in range(s.start, s.stop)]
        if cs:
            for k, name in enumerate(names):
                out[f"weight/{label}/{name}"] = float(w[k, cs].mean())
    return out


def doubt_scores(predicted, doubt, usual, stream: Stream) -> dict[str, float]:
    if "regime" not in stream.groups:  # the world of phase 1 has none of the channels below
        return {}
    rows = slice(len(stream.obs) // 2, len(stream.obs) - 1)
    chance = ((stream.obs[1:] - stream.oracle[:-1]) ** 2)[rows]
    mistake = ((predicted[:-1] - stream.oracle[:-1]) ** 2)[rows]
    error = ((predicted[:-1] - stream.obs[1:]) ** 2)[rows]
    doubt, usual, size = doubt[rows], usual[rows], stream.obs.var(0)
    lamps, noise = stream.groups["lamps"].start, stream.groups["noise"]
    groups = {"ball": list(range(stream.groups["retina"].stop)), "blink lamp": [lamps]}
    groups |= {"pulse lamp": [lamps + 1], "noise": list(range(noise.start + 2, noise.stop))}
    others = ("steady", "drift", "echo", "regime", *SHIFTING)  # as combined.channels, if present
    groups |= {name: [stream.groups[name].start] for name in others if name in stream.groups}
    if "effect_0" in stream.groups:
        groups["effects"] = [s.start for g, s in stream.groups.items() if g.startswith("effect_")]
        groups["jumps"] = [stream.groups["jumps"].start]
    out, share, why = {}, [], []
    for group, cs in groups.items():
        for what, value in (("chance", chance), ("mistake", mistake), ("doubt", doubt)):
            out[f"{what}/{group}"] = float((value[:, cs] / size[cs]).mean())
        mine, his = [], []
        for c in cs:  # after a large error: was it a mistake, and did doubt say so beforehand?
            large = error[:, c] > max(np.quantile(error[:, c], 0.95), 1e-4)
            mine.append((doubt[:, c] / (usual[:, c] + 1e-6))[large])
            his.append((mistake[:, c] > chance[:, c])[large])
        out[f"tells/{group}"] = combined.ranks_above(np.concatenate(mine), np.concatenate(his))
        share += mine
        why += his
    out["tells/all channels"] = combined.ranks_above(np.concatenate(share), np.concatenate(why))
    return out


# ---------------------------------------------------------------- one run


def run(job: tuple[str, str, str, int], after=None, more=None) -> dict:
    """One design on one seed. `after(model)` is called once the stream has been run, and
    `more(predicted, stream)` adds scores of its own."""
    name, overrides, world, seed = job
    torch.set_num_threads(1)
    cfg = config(overrides, world)
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    first = first_round(model)
    names = list(first.names)
    watch = [c for c in (*SHIFTING, "regime") if c in stream.groups]
    cs = [stream.groups[c].start for c in watch]
    n, n_obs = stream.obs.shape
    predicted, doubt, usual = (np.zeros((n, n_obs)) for _ in range(3))
    used = np.zeros((n, len(names), len(cs)), np.float32)
    earned = np.full_like(used, np.nan)
    total = np.zeros((len(names), n_obs))
    recent = RunningMean(n_obs, 0.002)
    began = time.perf_counter()
    for t, obs in enumerate(stream.obs):
        if t:
            recent.update((predicted[t - 1] - obs) ** 2)
        predicted[t] = model.step(obs)
        doubt[t], usual[t] = model.doubt(), recent.value()
        used[t] = first.weights[:, cs]
        if hasattr(first.control, "ahead"):
            earned[t] = first.control.ahead[:, cs]
        if t >= n // 2:
            total += first.weights
    if after is not None:
        after(model)
    out = {"design": name, "world": world, "seed": seed}
    out["ms per step"] = 1000 * (time.perf_counter() - began) / n
    out |= combined.scores_of(predicted, stream) | event_scores(predicted, stream)
    if "shift_free" in stream.groups:
        out |= combined.after_changes(predicted, stream) | where_the_error_goes(predicted, stream)
    out |= doubt_scores(predicted, doubt, usual, stream)
    if more is not None:
        out |= more(predicted, stream)
    for bank in (False, True):  # the pick-up script's rule, with the change detector added
        pickup.right_tools = lambda c, n, bank=bank: right_tools(c, n, bank)
        for kind, w in (("used", used), ("earned", earned)):
            if bank and "bank" not in names:
                continue
            kind = f"{kind}, bank as mean" if bank else kind
            if not np.isnan(w).all():
                for i, channel in enumerate(watch):
                    needed = stream.needed[channel]
                    out |= pickup._by_change(kind, channel, w[:, :, i], needed, names)
    return out | group_weights(total / (n - n // 2), names, stream)


def show(rows: list[dict]) -> None:
    names = list(dict.fromkeys(r["design"] for r in rows))
    print(" " * 44, " ".join(f"{n[:14]:>14}" for n in names))
    keys = list(dict.fromkeys(k for r in rows for k in r if k not in ("design", "world", "seed")))
    for k in keys:
        cells = []
        for name in names:
            vals = [r[k] for r in rows if r["design"] == name and k in r]
            cells.append(f"{np.nanmean(vals):14.4f}" if vals else " " * 14)
        print(f"{k[:44]:44}", " ".join(cells))


def main(world: str, first: int, seeds: int, designs: list[str]) -> None:
    parsed = [tuple(part.strip() for part in d.split(":", 1)) for d in designs]
    jobs = [(n, o, world, s) for n, o in parsed for s in range(first, first + seeds)]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(run, jobs))
    show(rows)
    out = new_run_dir(f"units-router-{world.split(':')[0]}", first)
    resolved = {n: config(o, world) for n, o in parsed}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (out / "results.json").write_text(
        json.dumps({"world": world, "designs": parsed, "rows": rows}, indent=1)
    )
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
