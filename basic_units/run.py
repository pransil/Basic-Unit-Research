"""The one entry point.

    uv run python -m basic_units.run --config configs/x.yaml [--set key=value ...]

Writes a run dir with config.yaml (fully resolved, so `--config <run dir>/config.yaml` repeats the
run), meta.json (git SHA, seed, versions) and metrics.jsonl. So far (M0) a run only logs one draw
from each RNG as step 0, which shows whether two runs share a seed. The online loop comes in M2.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from basic_units.utils.config import load_config
from basic_units.utils.repro import run_metadata, seed_everything
from basic_units.utils.runs import MetricsLog, new_run_dir


def run(cfg: dict, name: str) -> Path:
    """Run one experiment from a resolved config, and return its run dir."""
    out = new_run_dir(name, cfg["seed"])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = {"name": name, "seed": cfg["seed"], **run_metadata()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    seed_everything(cfg["seed"])
    with MetricsLog(out / "metrics.jsonl") as log:
        log.write(
            0,
            rng_python=random.random(),
            rng_numpy=np.random.rand(),
            rng_torch=torch.rand(()),
        )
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
