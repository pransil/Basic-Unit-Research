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


def run(job: tuple[str, str, str, int]) -> dict:
    keep = {}

    def watch(model):
        first = base.first_round(model)
        keep["selector"] = getattr(first, "selector", None)

    out = base.run(job, after=watch)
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


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
