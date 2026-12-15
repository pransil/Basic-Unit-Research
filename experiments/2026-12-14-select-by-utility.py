"""The new units placed on channels by utility (selection.py), against the hand placement of PR 13.

    uv run python experiments/2026-12-14-select-by-utility.py <world> <first seed> <seeds> \
        "<name>: <overrides>" ...

Worlds and designs as in experiments/2026-12-14-units-in-router.py, which this reuses: every score
there, plus for every design that selects, the selector's history (every trial's gains, losses and
decisions) and the kinds it found, so that the record (basic_units/registry.py) can learn from the
run. Results: experiments/2026-12-14-select-by-utility.md.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from basic_units.utils.runs import new_run_dir

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "units_in_router", HERE / "2026-12-14-units-in-router.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

WORKERS = 4


def plain(history: list[dict]) -> list[dict]:
    """The selector's history with its tuple keys written as "unit/group/variant"."""
    return [
        {
            "step": h["step"],
            "gains": {"/".join(k): v for k, v in h["gains"].items()},
            "losses": {"/".join(k): v for k, v in h["losses"].items()},
            "decisions": h["decisions"],
        }
        for h in history
    ]


WINDOWS = {"early": (2000, 8000), "middle": (8000, 25000)}  # before the first trial ends; after


def windows(predicted, stream) -> dict[str, float]:
    """Excess error per channel group, and their mean, over each of WINDOWS: as eval.summary
    scores the second half, and the event groups as base.event_scores does."""
    from basic_units.eval import errors, group_means

    out = {}
    for label, (a, b) in WINDOWS.items():
        mine = group_means(errors(predicted, stream, a, b))
        best = group_means(errors(stream.oracle, stream, a, b))
        excess = {}
        for group in mine:
            spread = np.mean(stream.obs[a + 1 : b + 1, stream.groups[group]].var(0))
            excess[group] = float((mine[group] - best[group]) / spread) if spread else np.nan
            out[f"{label}/excess/{group}"] = excess[group]
        # a group that does not move in the window (regime, steady, in a short one) is left out
        out[f"{label}/excess/mean"] = float(np.nanmean(list(excess.values())))
        for name, prefix in base.EVENT_GROUPS.items():
            cs = [s.start for g, s in stream.groups.items() if g.startswith(prefix)]
            if cs:
                y = stream.obs[a + 1 : b + 1, cs]
                m = ((predicted[a:b, cs] - y) ** 2).mean(0)
                o = ((stream.oracle[a:b, cs] - y) ** 2).mean(0)
                out[f"{label}/excess/{name}"] = float(np.mean((m - o) / y.var(0)))
    return out


def run(job: tuple[str, str, str, int]) -> dict:
    keep = {}

    def watch(model):
        first = base.first_round(model)
        keep["selector"] = getattr(first, "selector", None)

    out = base.run(job, after=watch, more=windows)
    selector = keep.get("selector")
    if selector is not None:
        out["selection"] = {
            "kinds": selector.kinds,
            "history": plain(selector.history),
            "placed": selector.placements(),
        }
    return out


def main(world: str, first: int, seeds: int, designs: list[str]) -> None:
    parsed = [tuple(part.strip() for part in d.split(":", 1)) for d in designs]
    jobs = [(n, o, world, s) for n, o in parsed for s in range(first, first + seeds)]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(run, jobs))
    base.show([{k: v for k, v in r.items() if k != "selection"} for r in rows])
    out = new_run_dir(f"select-{world.split(':')[0]}", first)
    resolved = {n: base.config(o, world) for n, o in parsed}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (out / "results.json").write_text(
        json.dumps({"world": world, "designs": parsed, "rows": rows}, indent=1)
    )
    print(out)


KEYS = ("mean", "ball", "lamps", "effects", "jumps", "echo", "regime", "split/blink", "split/pulse")


def table(paths: list[str], against: str = "hand", prefix: str = "late") -> None:
    """Mean over seeds per world and design, and on how many seeds each design beats `against`
    (lower excess error; higher split score). Rows of every results.json given, pooled."""
    import numpy as np

    rows = [r for p in paths for r in json.loads(Path(p).read_text())["rows"]]
    for r in rows:
        r["design"] = "hand" if r["design"] == "full" else r["design"]
        r[f"{prefix}/excess/ball"] = r.get(f"{prefix}/excess/retina")
    worlds = sorted({r["world"] for r in rows})
    for world in worlds:
        mine = [r for r in rows if r["world"] == world]
        designs = sorted({r["design"] for r in mine})
        ref = {r["seed"]: r for r in mine if r["design"] == against}
        print(
            f"\n{world}: "
            + ", ".join(f"{d} {sum(r['design'] == d for r in mine)} seeds" for d in designs)
        )
        print(f"{'':14}" + "".join(f"{d:>16}" for d in designs))
        for key in (*KEYS, "ms per step"):
            full = key if key.startswith(("split", "ms")) else f"{prefix}/excess/{key}"
            full = f"late/{key}" if key.startswith("split") else full
            cells = []
            for d in designs:
                got = {r["seed"]: r.get(full) for r in mine if r["design"] == d}
                got = {s: v for s, v in got.items() if v is not None}
                if not got:
                    cells.append(f"{'':>16}")
                    continue
                m = np.mean(list(got.values()))
                both = [s for s in got if s in ref and ref[s].get(full) is not None]
                up = key.startswith("split")
                wins = sum((got[s] > ref[s][full]) if up else (got[s] < ref[s][full]) for s in both)
                tag = (
                    f" ({wins}/{len(both)})"
                    if d != against and both and key != "ms per step"
                    else ""
                )
                cells.append(f"{m:>9.4f}{tag:>7}")
            print(f"{key:14}" + "".join(cells))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        at = sys.argv[2] if sys.argv[2] in ("late", *WINDOWS) else "late"
        table([a for a in sys.argv[2:] if a != at], prefix=at)
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
