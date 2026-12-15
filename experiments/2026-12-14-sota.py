"""The SoTA run, by hand at milestones only (the user's choice). Not part of the regular panel.

    uv run --with chronos-forecasting --with boto3 python experiments/2026-12-14-sota.py \
        worlds [first seed] [seeds]
    uv run --with chronos-forecasting --with boto3 python experiments/2026-12-14-sota.py \
        data <csv> <target> [systems]

worlds  Chronos-2 on our four worlds, scored like the panel of experiments/2026-12-14-baselines.py
        (same worlds, seeds, second half), so its rows sit next to the panel's. It predicts only
        the second half; it does not learn, so the first half would tell nothing.
data    the online forecasting protocol (basic_units/sota.py) on a public series, e.g. ETTh1.csv
        with target OT (from the ETDataset repo) or weather.csv with target OT. Systems default to
        all in sota.SETTINGS. Add `univariate` after the target for the target column alone.

Chronos-2's weights download on first use from s3://autogluon/chronos-2 (or set
SETTINGS["chronos"]["model"] to "amazon/chronos-2" for Hugging Face). Results go to a run dir.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from basic_units.sota import SETTINGS, ChronosPredictor, load_chronos, run_protocol
from basic_units.utils.runs import new_run_dir
from basic_units.world.generator import generate

HERE = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worlds(first: int, seeds: int) -> None:
    panel = _load("2026-12-14-baselines")
    s = SETTINGS["chronos"]
    predictor = ChronosPredictor(load_chronos(s["model"]), s["context"], s["batch"], True)
    rows = []
    for world in panel.uir.WORLDS:
        for seed in range(first, first + seeds):
            cfg = panel.uir.config("config=configs/units.yaml", world)
            stream = generate(cfg["world"], seed)
            predicted = predictor.predict_all(stream.obs, start=len(stream.obs) // 2)
            row = {"system": "chronos-2", "world": world, "seed": seed}
            rows.append(row | panel.scores(predicted, stream))
            print(world, seed, round(rows[-1]["late/excess/mean"], 4), flush=True)
    out = new_run_dir("sota-worlds", first)
    (out / "results.json").write_text(json.dumps({"settings": s, "rows": rows}, indent=1))
    for world in panel.uir.WORLDS:
        print(f"\n== {world}")
        panel.show([r for r in rows if r["world"] == world])
    print(out)


def data(path: str, target: str, rest: list[str]) -> None:
    univariate = "univariate" in rest
    systems = [s for s in rest if s != "univariate"] or list(SETTINGS)
    rows = []
    for system in systems:
        rows.append(run_protocol(Path(path), system, target, seed=0, univariate=univariate))
        r = rows[-1]
        print(f"{system:12} mse {r['mse']:.4f}  target {r['mse target']:.4f}", end="  ")
        print(
            f"to persistence {r['ratio to persistence']:.3f}  {r['ms per step']:.2f} ms", flush=True
        )
    out = new_run_dir(f"sota-{Path(path).stem}", 0)
    (out / "results.json").write_text(json.dumps({"settings": SETTINGS, "rows": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    if sys.argv[1] == "worlds":
        worlds(
            int(sys.argv[2]) if len(sys.argv) > 2 else 500,
            int(sys.argv[3]) if len(sys.argv) > 3 else 5,
        )
    else:
        data(sys.argv[2], sys.argv[3], sys.argv[4:])
