"""The SoTA run, by hand at milestones only (the user's choice). Not part of the regular panel.

    ONENET_ROOT=<OneNet fork> uv run --with chronos-forecasting --with einops --with pandas \
        python experiments/2026-12-14-sota.py worlds [first seed] [seeds] \
        [systems: chronos,onenet] [worlds: shift,events,levels,phase1]
    (same prefix) python experiments/2026-12-14-sota.py data <csv> <target> [systems]

worlds  Chronos and OneNet on our four worlds, scored like the panel of
        experiments/2026-12-14-baselines.py (same worlds, seeds, second half), so their rows sit
        next to the panel's. Chronos does not learn: it predicts the second half from context.
        OneNet trains offline on the first half (its own protocol), then learns online.
data    the online forecasting protocol (basic_units/sota.py) on a public series, e.g. ETTh1.csv
        with target OT (from the ETDataset repo) or weather.csv with target OT. Systems default to
        all in sota.SETTINGS. Add `univariate` after the target for the target column alone.

The Chronos weights download on first use from Hugging Face: "amazon/chronos-3-mini" by default,
or the model in $CHRONOS_MODEL (e.g. CHRONOS_MODEL=amazon/chronos-2). An s3:// model also needs
`--with boto3 --with requests`. OneNet's code comes from the
fork pransil/OneNet at the commit reviewed on 2026-12-15 (65eed9d); it never touches the network.
Results go to a run dir.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from basic_units.sota import SETTINGS, ChronosPredictor, load_chronos, make_model, run_protocol
from basic_units.utils.runs import new_run_dir
from basic_units.world.generator import generate

HERE = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict_world(system: str, obs: np.ndarray, seed: int, pipeline=None) -> np.ndarray:
    """Predictions for the second half of a world's stream (rows of the first half stay 0).
    Chronos predicts from its context only. OneNet follows its own protocol: offline training on
    the first half, then online through the second."""
    half = len(obs) // 2
    if system == "chronos":
        s = SETTINGS["chronos"]
        predictor = ChronosPredictor(pipeline, s["context"], s["batch"], multivariate=True)
        return predictor.predict_all(obs, start=half)
    if system == "onenet":
        torch.set_num_threads(1)
        model = make_model("onenet", obs.shape[1], seed)
        model.pretrain(obs[:half], epochs=SETTINGS["onenet"]["epochs"], seed=seed)
        model.warm(obs[:half])
        out = np.zeros(obs.shape)
        out[half:] = [model.step(o) for o in obs[half:]]
        return out
    raise ValueError(f"unknown system {system!r}")


def worlds(first: int, seeds: int, systems: list[str], names: list[str] | None = None) -> None:
    panel = _load("2026-12-14-baselines")
    pipeline = load_chronos(SETTINGS["chronos"]["model"]) if "chronos" in systems else None
    out = new_run_dir("sota-worlds", first)
    settings = {s: SETTINGS[s] for s in systems if s in SETTINGS}
    print("results:", out / "results.json", flush=True)
    rows = []
    for world in names or list(panel.uir.WORLDS):
        for seed in range(first, first + seeds):
            cfg = panel.uir.config("config=configs/units.yaml", world)
            stream = generate(cfg["world"], seed)
            for system in systems:
                began = time.perf_counter()
                predicted = predict_world(system, stream.obs, seed, pipeline)
                row = {"system": system, "world": world, "seed": seed}
                row["minutes"] = (time.perf_counter() - began) / 60
                rows.append(row | panel.scores(predicted, stream))
                # saved after every row, so a run that stops keeps what it finished
                results = {"settings": settings, "rows": rows}
                (out / "results.json").write_text(json.dumps(results, indent=1))
                groups = {
                    k.removeprefix("late/excess/"): round(v, 3)
                    for k, v in rows[-1].items()
                    if k.startswith("late/excess/") and v is not None
                }
                print(world, seed, system, groups, flush=True)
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
        first = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        systems = sys.argv[4].split(",") if len(sys.argv) > 4 else ["chronos", "onenet"]
        names = sys.argv[5].split(",") if len(sys.argv) > 5 else None
        worlds(first, seeds, systems, names)
    else:
        data(sys.argv[2], sys.argv[3], sys.argv[4:])
