"""How fast do the tools' weights follow a change in the balance between sequence and chance?

    uv run python experiments/2026-12-13-combined.py shift <first seed> <seeds> "<name>: <overrides>" ...
    uv run python experiments/2026-12-13-combined.py doubt <first seed> <seeds> "<name>: <overrides>" ...

shift   the error by steps since the balance changed
plain   only the scores for the whole stream, also for worlds without the shifting channels
loss    the error on the ball after the linear model is taken away, in every round, at step 40,000
signals which flashes the first round trusts at the end, per shifting channel: the right one (found,
        with its lag) and others (wrong). On shift_free every one is wrong
doubt   splits every error into chance (what the oracle gets wrong too) and mistake (how far the
        prediction is from the oracle's), and asks whether the model can tell them apart

Each design is a name and the config overrides that make it, on top of configs/shift.yaml, or of
another file if the first one is config=<file>. In an override, ~ stands for a space. Results and
conclusions: experiments/2026-12-13-combined.md.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from basic_units import eval as ev
from basic_units import models
from basic_units.run import online
from basic_units.trust import Kinds, OwnHistory
from basic_units.units.gate import RunningMean
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.extra import LINEAR
from basic_units.world.generator import Stream, generate
from basic_units.world.shift import SHIFTING, ideal_without_signal

CONFIG = "configs/shift.yaml"
SPANS = ((-20, 0), (0, 1), (1, 3), (3, 6), (6, 12), (12, 25), (25, 60), (60, 150))


def after_changes(predicted: np.ndarray, stream: Stream) -> dict[str, float]:
    """Squared error above the oracle's (1 = the channel's variance) by steps since the change, in
    the second half of the stream. Step 0 is the first one under the new balance."""
    out, n = {}, len(stream.obs)
    for name in SHIFTING:
        c, needed = stream.groups[name].start, stream.needed[name]
        above = np.zeros(n)  # row t is about step t, not t + 1
        above[1:] = (predicted[:-1, c] - stream.oracle[:-1, c]) ** 2
        starts = np.flatnonzero(np.diff(needed)) + 2
        out[f"{name}/all"] = float(above[n // 2 :].mean())
        for kind, leads in (("to_sequence", True), ("to_chance", False)):
            at = [t for t in starts if (needed[t - 1] == LINEAR) == leads and n // 2 < t < n - 150]
            for low, high in SPANS:
                rows = [above[t + low : t + high].mean() for t in at]
                out[f"{name}/{kind}/{low}..{high}"] = float(np.mean(rows))
    return out


def ideal(stream: Stream, cfg: dict) -> np.ndarray:
    out = stream.oracle.copy()
    for name in SHIFTING:
        c = stream.groups[name].start
        x, oracle, needed = stream.obs[:, c], stream.oracle[:, c], stream.needed[name]
        out[:, c] = ideal_without_signal(x, oracle, needed, cfg["world"]["extra"]["shift"])
    return out


def told(stream: Stream, order: int) -> np.ndarray:
    """What the tools could do if someone told them the phase: the sequence tool learns and speaks
    only while the sequence leads, and the mean (0) speaks otherwise."""
    out, tool = stream.oracle.copy(), OwnHistory(len(SHIFTING), order, 0.01)
    cs = [stream.groups[name].start for name in SHIFTING]
    leads = np.stack([stream.needed[name] == LINEAR for name in SHIFTING], axis=1)
    for t, obs in enumerate(stream.obs[:, cs].astype(float)):
        tool.focus = leads[t - 1].astype(float)
        out[t, cs] = np.where(leads[t], tool.step(obs), 0)
    return out


def config(overrides: str) -> dict:
    changes = [o.replace("~", " ") for o in overrides.split()]
    path = CONFIG
    if changes and changes[0].startswith("config="):
        path = changes.pop(0).removeprefix("config=")
    return load_config(path, changes)


def start(overrides: str, seed: int) -> tuple:
    torch.set_num_threads(1)
    cfg = config(overrides)
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    return models.build(cfg["model"], cfg, stream.obs.shape[1]), stream


def shift_of(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    torch.set_num_threads(1)
    cfg = config(overrides)
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    if name == "ideal":
        predicted = ideal(stream, cfg)
    elif name == "told":
        predicted = told(stream, cfg["levels"]["order"])
    else:
        predicted = online(models.build(cfg["model"], cfg, stream.obs.shape[1]), stream.obs)
    out = {"design": name, "seed": seed} | after_changes(predicted, stream)
    return out | scores_of(predicted, stream)


def scores_of(predicted: np.ndarray, stream: Stream) -> dict[str, float]:
    wanted = ("late/excess", "late/motif", "late/skill/lamps", "late/split")
    return {k: v for k, v in ev.summary(predicted, stream).items() if k.startswith(wanted)}


def plain_of(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    model, stream = start(overrides, seed)
    began = time.perf_counter()
    predicted = online(model, stream.obs)
    ms = 1000 * (time.perf_counter() - began) / len(stream.obs)
    return {"design": name, "seed": seed, "ms per step": ms} | scores_of(predicted, stream)


def signals_of(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    model, stream = start(overrides, seed)
    online(model, stream.obs)
    layer = getattr(model, "slow", model)  # inside the fast unit
    layer = getattr(layer, "first", layer)  # the first round
    heralds, out = layer.control.heralds, {"design": name, "seed": seed}
    for kind in SHIFTING:
        channel = stream.groups[kind].start
        right = stream.groups.get(kind.replace("shift", "signal"), slice(-1, -1)).start
        pairs = [(heralds.trusted(tool, channel), tool) for tool in range(len(layer.names))]
        pairs = [(herald, tool) for herald, tool in pairs if herald is not None]
        lags = [heralds.lag(herald, tool, channel) for herald, tool in pairs if herald == right]
        out[f"{kind}: found"] = float(bool(lags))
        out[f"{kind}: lag"] = float(np.mean(lags)) if lags else float("nan")
        out[f"{kind}: wrong"] = float(len(pairs) - len(lags))
    return out


def loss_of(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    out = {"design": name, "seed": seed}
    for lost in (False, True):
        model, stream = start(overrides, seed)
        ball, at = stream.groups["retina"], 40000
        predicted = np.empty_like(stream.obs)
        for t, obs in enumerate(stream.obs):
            if lost and t == at:
                layers = [model.first, model.second] if hasattr(model, "first") else [model]
                for layer in layers:
                    layer.switch_off(layer.names.index("linear"))
            predicted[t] = model.step(obs)
        error = ((predicted[:-1] - stream.obs[1:])[:, ball] ** 2).mean(1)
        for low, high in ((0, 500), (500, 2000), (2000, 8000)):
            what = "without" if lost else "with"
            out[f"{low}-{high} {what} (x1000)"] = 1000 * float(error[at + low : at + high].mean())
    return out


def channels(stream: Stream) -> dict[str, list[int]]:
    """Channels by what they ask for, without the two noise channels that others repeat."""
    lamps, noise = stream.groups["lamps"].start, stream.groups["noise"]
    out = {"ball": list(range(stream.groups["retina"].stop)), "blink lamp": [lamps]}
    out |= {"pulse lamp": [lamps + 1], "noise": list(range(noise.start + 2, noise.stop))}
    others = ("steady", "drift", "echo", "regime", *SHIFTING)
    return out | {name: [stream.groups[name].start] for name in others}


def ranks_above(score: np.ndarray, yes: np.ndarray) -> float:
    """Chance that a row where `yes` holds scores above one where it does not; ties count half."""
    if not 10 < yes.sum() < len(yes) - 10:
        return float("nan")
    _, group, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[group]
    n = yes.sum()
    return float((rank[yes].sum() - n * (n + 1) / 2) / (n * (len(yes) - n)))


def doubt_of(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    model, stream = start(overrides, seed)
    predicted, doubt, usual = (np.zeros(stream.obs.shape) for _ in range(3))
    kinds, recent = Kinds(stream.obs.shape[1]), RunningMean(stream.obs.shape[1], 0.002)
    verdicts = np.zeros(stream.obs.shape, dtype=int)
    for t, obs in enumerate(stream.obs):
        if t:
            square = (predicted[t - 1] - obs) ** 2
            kinds.update(square, doubt[t - 1])
            recent.update(square)
        predicted[t] = model.step(obs)
        doubt[t], usual[t], verdicts[t] = model.doubt(), recent.value(), kinds.verdict()
    rows = slice(len(stream.obs) // 2, len(stream.obs) - 1)
    chance = ((stream.obs[1:] - stream.oracle[:-1]) ** 2)[rows]
    mistake = ((predicted[:-1] - stream.oracle[:-1]) ** 2)[rows]
    error = ((predicted[:-1] - stream.obs[1:]) ** 2)[rows]
    doubt, usual, size = doubt[rows], usual[rows], stream.obs.var(0)

    out, share, why = {"design": name, "seed": seed}, [], []
    for group, cs in channels(stream).items():
        for what, value in (("chance", chance), ("mistake", mistake), ("doubt", doubt)):
            out[f"{what}/{group}"] = float((value[:, cs] / size[cs]).mean())
        mine, his = [], []
        for c in cs:  # after a large error: was it a mistake, and did doubt say so beforehand?
            large = error[:, c] > max(np.quantile(error[:, c], 0.95), 1e-4)
            mine.append((doubt[:, c] / (usual[:, c] + 1e-6))[large])
            his.append((mistake[:, c] > chance[:, c])[large])
        out[f"tells/{group}"] = ranks_above(np.concatenate(mine), np.concatenate(his))
        for when, (a, b) in {"early": (2000, 12000), "late": (25000, 50000)}.items():
            for kind, name_of_kind in enumerate(("random", "disagree", "falling")):
                out[f"{when}: {name_of_kind}/{group}"] = float((verdicts[a:b, cs] == kind).mean())
        share += mine
        why += his
    out["tells/all channels"] = ranks_above(np.concatenate(share), np.concatenate(why))
    return out


def show(rows: list[dict], key: str) -> None:
    names = list(dict.fromkeys(r[key] for r in rows))
    print(" " * 34, " ".join(f"{n[:13]:>13}" for n in names))
    for k in rows[0]:
        if k not in (key, "seed"):
            means = [np.nanmean([r[k] for r in rows if r[key] == n]) for n in names]
            print(f"{k:34}", " ".join(f"{m:13.3f}" for m in means))


WORK = {
    "shift": shift_of,
    "plain": plain_of,
    "loss": loss_of,
    "signals": signals_of,
    "doubt": doubt_of,
}


def main(what: str, first: int, seeds: int, designs: list[str]) -> None:
    parsed = [tuple(part.strip() for part in d.split(":", 1)) for d in designs]
    jobs = [(name, changes, s) for name, changes in parsed for s in range(first, first + seeds)]
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(WORK[what], jobs))
    show(rows, "design")
    out = new_run_dir(f"combined-{what}", first)
    (out / "results.json").write_text(json.dumps({"designs": parsed, "rows": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
