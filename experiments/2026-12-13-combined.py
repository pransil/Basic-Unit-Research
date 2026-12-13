"""How fast do the tools' weights follow a change in the balance between sequence and chance?

    uv run python experiments/2026-12-13-combined.py shift <first seed> <seeds> "<name>: <overrides>" ...

Each design is a name and the config overrides that make it, on top of configs/shift.yaml. Results
and conclusions: experiments/2026-12-13-combined.md.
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
from basic_units.run import online
from basic_units.trust import OwnHistory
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


def shift_of(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    torch.set_num_threads(1)
    cfg = load_config(CONFIG, [o.replace("~", " ") for o in overrides.split()])  # ~ = a space
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    if name == "ideal":
        predicted = ideal(stream, cfg)
    elif name == "told":
        predicted = told(stream, cfg["levels"]["order"])
    else:
        predicted = online(models.build(cfg["model"], cfg, stream.obs.shape[1]), stream.obs)
    scores = ev.summary(predicted, stream)
    keep = {k: v for k, v in scores.items() if k.startswith(("late/excess", "late/motif"))}
    return {"design": name, "seed": seed} | after_changes(predicted, stream) | keep


def show(rows: list[dict], key: str) -> None:
    names = list(dict.fromkeys(r[key] for r in rows))
    print(" " * 34, " ".join(f"{n[:13]:>13}" for n in names))
    for k in rows[0]:
        if k not in (key, "seed"):
            means = [np.nanmean([r[k] for r in rows if r[key] == n]) for n in names]
            print(f"{k:34}", " ".join(f"{m:13.3f}" for m in means))


def main(what: str, first: int, seeds: int, designs: list[str]) -> None:
    parsed = [tuple(part.strip() for part in d.split(":", 1)) for d in designs]
    jobs = [(name, changes, s) for name, changes in parsed for s in range(first, first + seeds)]
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map({"shift": shift_of}[what], jobs))
    show(rows, "design")
    out = new_run_dir(f"combined-{what}", first)
    (out / "results.json").write_text(json.dumps({"designs": parsed, "rows": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
