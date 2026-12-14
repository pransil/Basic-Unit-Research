"""How many steps until the weight moves to the right tool, when a process starts or stops?

    uv run python experiments/2026-12-14-pickup.py <first seed> <seeds> "<name>: <overrides>" ...

The error by steps since a change is in experiments/2026-12-13-combined.md. This records the weights
themselves, per step, on the channels whose right tool changes:

shift_free, shift_now, shift_later   sequence leads (any tool that predicts a pattern is right:
                                     sequence, seeker, linear, full) or chance leads (mean is right)
regime                               holds still (persistence is right) or follows echo's rule, which
                                     needs the context (only the slow unit, full, can do it)

For the combined design two weights are kept: `used`, what the prediction was made with (after the
learned gate), and `earned`, the trust from evidence alone (TrustControl.ahead). For the others only
`used`. All weights are those of the first round (the second round only corrects what is left).
Overrides as in experiments/2026-12-13-combined.py. Results: experiments/2026-12-14-pickup.md.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from basic_units import models
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.extra import CONTEXT, LINEAR, PERSISTENCE
from basic_units.world.generator import generate
from basic_units.world.shift import SHIFTING

CONFIG = "configs/shift.yaml"
CHANNELS = (*SHIFTING, "regime")
PATTERN = ("sequence", "seeker", "linear", "full")
SPANS = ((0, 1), (1, 3), (3, 6), (6, 12), (12, 25), (25, 60), (60, 150), (150, 300))
CROSS = 0.5  # "picked up" = the right tools hold at least this share of the weight


def config(overrides: str) -> dict:
    changes = [o.replace("~", " ") for o in overrides.split()]
    path = CONFIG
    if changes and changes[0].startswith("config="):
        path = changes.pop(0).removeprefix("config=")
    return load_config(path, changes)


def right_tools(channel: str, names: list[str]) -> dict[int, np.ndarray]:
    """For each value of `needed`, a mask of the tools that are right for it."""
    pick = lambda wanted: np.array([n in wanted for n in names])  # noqa: E731
    if channel == "regime":
        return {PERSISTENCE: pick(("persistence",)), CONTEXT: pick(("full",))}
    return {LINEAR: pick(PATTERN), 1: pick(("mean",))}  # 1 = MEAN


def record(job: tuple[str, str, int]) -> dict:
    name, overrides, seed = job
    torch.set_num_threads(1)
    cfg = config(overrides)
    stream = generate(cfg["world"], seed)
    seed_everything(seed)
    model = models.build(cfg["model"], cfg, stream.obs.shape[1])
    layer = getattr(model, "slow", model)  # inside the fast unit
    layer = getattr(layer, "first", layer)  # the first round
    cs = [stream.groups[c].start for c in CHANNELS]
    n = len(stream.obs)
    used = np.zeros((n, len(layer.names), len(cs)), np.float32)
    earned = np.full_like(used, np.nan)
    for t, obs in enumerate(stream.obs):
        model.step(obs)
        used[t] = layer.weights[:, cs]
        if hasattr(layer.control, "ahead"):
            earned[t] = layer.control.ahead[:, cs]
    out = {"design": name, "seed": seed}
    for kind, weights in (("used", used), ("earned", earned)):
        if np.isnan(weights).all():
            continue
        for i, channel in enumerate(CHANNELS):
            out |= _by_change(kind, channel, weights[:, :, i], stream.needed[channel], layer.names)
    return out


def _by_change(kind: str, channel: str, w: np.ndarray, needed: np.ndarray, names) -> dict:
    """Share of weight on the right tools, by steps since the change, in the second half. Row t of
    `w` predicts step t + 1; `needed[t]` is about step t + 1 too. Step 0 is the first step under the
    new rule, as in experiments/2026-12-13-combined.py."""
    masks, out, n = right_tools(channel, list(names)), {}, len(w)
    share = np.zeros(n)
    for value, mask in masks.items():
        on = needed == value
        share[on] = w[on][:, mask].sum(1) / np.maximum(w[on].sum(1), 1e-12)
    starts = np.flatnonzero(np.diff(needed)) + 1  # first row that predicts under the new rule
    for value in masks:
        label = _label(channel, value)
        at = [t for t in starts if needed[t] == value and n // 2 < t < n - 300]
        if not at:
            continue
        for low, high in SPANS:
            out[f"{kind}/{channel}/{label}/{low}..{high}"] = float(
                np.mean([share[t + low : t + high].mean() for t in at])
            )
        steps = []
        for t in at:
            end = next((e for e in starts if e > t), n)
            above = np.flatnonzero(share[t:end] >= CROSS)
            steps.append(float(above[0]) if len(above) else np.nan)
        steps = np.array(steps)
        out[f"{kind}/{channel}/{label}/median steps to {CROSS}"] = float(np.nanmedian(steps))
        out[f"{kind}/{channel}/{label}/never"] = float(np.isnan(steps).mean())
        out[f"{kind}/{channel}/{label}/changes"] = float(len(at))
        hold = [share[t : next((e for e in starts if e > t), n)].mean() for t in at]
        out[f"{kind}/{channel}/{label}/mean over phase"] = float(np.mean(hold))
    return out


def _label(channel: str, value: int) -> str:
    if channel == "regime":
        return "to_echo" if value == CONTEXT else "to_hold"
    return "to_sequence" if value == LINEAR else "to_chance"


def main(first: int, seeds: int, designs: list[str]) -> None:
    jobs = [
        (name.strip(), overrides, seed)
        for name, _, overrides in (d.partition(":") for d in designs)
        for seed in range(first, first + seeds)
    ]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(record, jobs))
    out = new_run_dir("pickup", first)
    (out / "results.json").write_text(json.dumps({"designs": designs, "rows": rows}, indent=1))
    keys = sorted({k for r in rows for k in r if k not in ("design", "seed")})
    for key in keys:
        line = []
        for name in dict.fromkeys(r["design"] for r in rows):
            vals = [r[key] for r in rows if r["design"] == name and key in r]
            if vals:
                line.append(f"{name} {np.mean(vals):.3f}±{np.std(vals):.3f}")
        print(f"{key:55s} " + "  ".join(line))
    print(out)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
