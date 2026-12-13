"""The one entry point: one model, one seed, one pass over the stream.

    uv run python -m basic_units.run --config configs/x.yaml [--set key=value ...]

Writes a run dir with
  config.yaml    fully resolved, so `--config <run dir>/config.yaml` repeats the run
  meta.json      git SHA, seed, versions
  metrics.jsonl  one row per `eval.window` steps: the error made BEFORE each target was seen
  summary.json   scores for the whole stream (see eval.summary), and the time per step
  errors.npz     squared error of every row, for plots
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from basic_units import eval as ev
from basic_units import models
from basic_units.utils.config import load_config
from basic_units.utils.repro import run_metadata, seed_everything
from basic_units.utils.runs import MetricsLog, new_run_dir
from basic_units.world.generator import Stream, generate


def make_model(cfg: dict, stream: Stream):
    """The model named in the config. Only the oracle is given the stream's own predictions."""
    n_obs = stream.obs.shape[1]
    match cfg["model"]:
        case "persistence":
            return ev.Persistence()
        case "oracle":
            return ev.Replay(stream.oracle)
        case "linear_ar":
            return ev.LinearAR(n_obs, **cfg["linear_ar"])
    return models.build(cfg["model"], cfg, n_obs, stream.obs)


def online(
    model,
    obs: np.ndarray,
    window: int | None = None,
    report: Callable[[np.ndarray, int, int], None] | None = None,
) -> np.ndarray:
    """Show the model one observation at a time and collect its prediction of the next.

    The model is handed step t + 1 only after its prediction of it has been stored, so nothing can
    leak. `report(predicted, start, stop)` is called after each window of scored rows.
    """
    obs = obs.view()
    obs.flags.writeable = False
    predicted = np.empty_like(obs)
    scored, start = len(obs) - 1, 0
    for t, seen in enumerate(obs):
        predicted[t] = model.step(seen)
        if report and (t + 1 - start == window or t + 1 == scored) and t < scored:
            report(predicted, start, t + 1)
            start = t + 1
    return predicted


def run(cfg: dict, name: str) -> Path:
    """Run one experiment from a resolved config, and return its run dir."""
    out = new_run_dir(name, cfg["seed"])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = {"name": name, "seed": cfg["seed"], **run_metadata()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    seed_everything(cfg["seed"])
    stream = generate(cfg["world"], cfg["seed"])
    model = make_model(cfg, stream)
    references = {"oracle": stream.oracle, "persistence": stream.obs}
    history: list[dict[str, float]] = []  # what the model says about itself, per window
    with MetricsLog(out / "metrics.jsonl") as log:

        def report(predicted: np.ndarray, start: int, stop: int) -> None:
            row = {}
            for who, p in {"mse": predicted, **references}.items():
                for group, value in ev.group_means(ev.errors(p, stream, start, stop)).items():
                    row[f"{who}/{group}"] = value
            history.append(model.stats() if hasattr(model, "stats") else {})
            log.write(stop, **row, **history[-1])

        began = time.perf_counter()
        predicted = online(model, stream.obs, cfg["eval"]["window"], report)
        seconds = time.perf_counter() - began

    scores = {
        "model": cfg["model"],
        "seed": cfg["seed"],
        "ms_per_step": 1000 * seconds / len(stream.obs),
        **ev.summary(predicted, stream),
        **{f"mean/{k}": float(np.mean([h[k] for h in history if k in h])) for k in history[-1]},
    }
    if hasattr(model, "fast"):
        scores |= ev.memory_summary(model.fast.lives(), stream)
    (out / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    np.savez_compressed(out / "errors.npz", **ev.errors(predicted, stream))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="basic_units.run", description="Run one experiment.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config overrides, applied in order, e.g. --set seed=3 world.steps=1000",
    )
    args = parser.parse_args(argv)
    print(run(load_config(args.config, args.overrides), name=args.config.stem))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
