"""Run several settings over several seeds in parallel, and report mean and spread.

    uv run python -m basic_units.sweep --config configs/a.yaml configs/b.yaml --seeds 5 \\
        [--set key=value ...] [--vary key=v1,v2 ...] [--jobs 8] [--show metric ...]

Every combination of the `--vary` values is run for every config and seed. Each run gets its own
run dir as usual; the sweep's dir holds results.json, with the settings, run dirs and statistics.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SHOW = [
    "skill/retina", "skill/lamps", "motif/blink", "motif/kick", "motif/pulse",
    "late/skill/retina", "late/skill/lamps", "late/motif/blink", "late/motif/kick", "late/motif/pulse",
]  # fmt: skip


def grid(vary: list[str]) -> list[list[str]]:
    """['a=1,2', 'b=x,y'] -> every combination, as lists of overrides. Commas inside [] stay."""
    axes = []
    for text in vary:
        key, _, values = text.partition("=")
        axes.append([f"{key}={v}" for v in re.split(r",(?![^\[]*\])", values)])
    return [list(combo) for combo in itertools.product(*axes)]


def aggregate(summaries: list[dict]) -> dict[str, dict]:
    """Mean, sample standard deviation and count of every number, over the seeds that have it."""
    out = {}
    for key in dict.fromkeys(k for s in summaries for k in s):
        values = [s[key] for s in summaries if isinstance(s.get(key), int | float)]
        values = [v for v in values if not math.isnan(v)]
        if values:
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            out[key] = {"mean": statistics.fmean(values), "sd": sd, "n": len(values)}
    return out


def _one(job: tuple[str, list[str], str]) -> str:
    """Run one setting on one seed, on one thread, and return its run dir."""
    import torch

    from basic_units.run import run
    from basic_units.utils.config import load_config

    torch.set_num_threads(1)
    config, overrides, name = job
    return str(run(load_config(config, overrides), name))


def table(results: list[dict], show: list[str]) -> str:
    width = max(len(r["label"]) for r in results)
    columns = [c for c in show if any(c in r["stats"] for r in results)]
    lines = [" | ".join([" " * width, *(f"{c:>15}" for c in columns)])]
    for r in results:
        cells = [r["stats"].get(c) for c in columns]
        lines.append(
            " | ".join(
                [r["label"].ljust(width)]
                + [f"{c['mean']:7.3f} ± {c['sd']:5.3f}" if c else " " * 15 for c in cells]
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="basic_units.sweep", description=__doc__)
    many = {"nargs": "+", "action": "extend", "default": []}
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, default=5, help="how many seeds to run")
    parser.add_argument("--first-seed", type=int, default=0, help="the first of them")
    parser.add_argument("--set", dest="overrides", **many)
    parser.add_argument("--vary", **many)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--show", nargs="+", default=SHOW)
    parser.add_argument("--name", default="sweep")
    args = parser.parse_args(argv)

    from basic_units.utils.runs import new_run_dir

    settings = [(c, combo) for c in args.config for combo in grid(args.vary)]
    jobs = [
        (config, [*args.overrides, *combo, f"seed={seed}"], Path(config).stem)
        for config, combo in settings
        for seed in range(args.first_seed, args.first_seed + args.seeds)
    ]
    if args.jobs == 1:
        dirs = [_one(job) for job in jobs]
    else:  # spawn, because torch does not survive a fork on macOS
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.jobs, mp_context=context) as pool:
            dirs = list(pool.map(_one, jobs))

    results = []
    for i, (config, combo) in enumerate(settings):
        mine = [Path(d) for d in dirs[i * args.seeds : (i + 1) * args.seeds]]
        summaries = [json.loads((d / "summary.json").read_text()) for d in mine]
        results.append(
            {
                "label": " ".join([Path(config).stem, *combo]),
                "config": config,
                "overrides": [*args.overrides, *combo],
                "runs": [d.name for d in mine],
                "stats": aggregate(summaries),
            }
        )
    out = new_run_dir(f"sweep-{args.name}" if args.name != "sweep" else "sweep", args.seeds)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(table(results, args.show))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
