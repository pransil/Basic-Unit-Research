"""The SoTA run, by hand at milestones (experiments/2026-12-14-sota.py; the user's choice: not run
often).

ChronosPredictor   a pretrained forecaster (Chronos-2) as a next-step predictor. It never learns
                   on the stream: each row's prediction comes from the last `context` observations
                   only, so all rows can be predicted in batches, and none sees its target.
load_csv           a public series (ETT, Weather, ...): one column per channel, the date dropped,
                   the target column last
run_protocol       the online forecasting protocol of FSNet, OneNet and CEP: z-scored with the
                   first 25% (warm-up, learned on but not scored), then every later step predicted
                   one step ahead and learned from; MSE over all channels and over the target

Chronos is not a dependency of the project. The script loads it with
`uv run --with chronos-forecasting --with boto3 ...`; this module only needs an object with its
`predict_quantiles(inputs, prediction_length, quantile_levels)`.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from basic_units import eval as ev
from basic_units.baselines import Kalman, OnlineRNN

# The settings of the panel (experiments/2026-12-14-baselines.py), chosen on our shift world.
SETTINGS = {
    "persistence": {},
    "rls forget": {"order": 4, "ridge": 1.0, "forget": 0.99},
    "rls": {"order": 4, "ridge": 1.0, "forget": 1.0},
    "kalman": {"q_level": 0.001, "q_trend": 0.0},
    "gru": {"hidden": 128, "window": 16, "lr": 3e-4},
    "lstm": {"hidden": 128, "window": 16, "lr": 3e-4},
    "router": {"config": "configs/combined.yaml"},  # PR 9's tools: no unit needs channel kinds
    "chronos": {"model": "s3://autogluon/chronos-2", "context": 512, "batch": 64},
}


class ChronosPredictor:
    """Row t of the result predicts step t + 1 from steps t + 1 - context .. t.

    multivariate  False: every channel is its own series. True: the channels go in together, so
                  the model may use one to predict another (Chronos-2 can; earlier ones cannot)
    """

    def __init__(self, pipeline, context: int, batch: int, multivariate: bool = False):
        self.pipeline, self.context, self.batch = pipeline, context, batch
        self.multivariate = multivariate

    def predict_all(self, obs: np.ndarray, start: int = 0) -> np.ndarray:
        """Predictions for rows `start` .. the last; rows before `start` are left at 0."""
        obs = np.asarray(obs, np.float32)
        out = np.zeros(obs.shape, np.float64)
        rows = list(range(start, len(obs)))
        for i in range(0, len(rows), self.batch):
            chunk = rows[i : i + self.batch]
            windows = [obs[max(0, t + 1 - self.context) : t + 1].T for t in chunk]
            if self.multivariate:
                inputs = [torch.from_numpy(np.ascontiguousarray(w)) for w in windows]
            else:
                inputs = [torch.from_numpy(np.ascontiguousarray(row)) for w in windows for row in w]
            _, means = self.pipeline.predict_quantiles(
                inputs, prediction_length=1, quantile_levels=[0.5]
            )
            flat = np.array([np.asarray(m, np.float64).reshape(-1)[0] for m in means])
            if self.multivariate:
                flat = np.array([np.asarray(m, np.float64).reshape(-1) for m in means])
            out[chunk] = flat.reshape(len(chunk), obs.shape[1])
        return out


def load_chronos(model: str):
    """The pipeline, on the CPU. Needs chronos-forecasting (and boto3 for an s3:// model)."""
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained(model, device_map="cpu")


# ---------------------------------------------------------------- public series


def load_csv(path: Path, target: str, univariate: bool = False) -> tuple[np.ndarray, list[str]]:
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    cols = [c for c in header[1:] if c != target] + [target]  # the first column is the date
    if univariate:
        cols = [target]
    index = [header.index(c) for c in cols]
    data = np.array([[float(r[i]) for i in index] for r in rows], dtype=np.float64)
    return data, cols


def normalise(data: np.ndarray, warm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-scores with the mean and spread of the warm-up part only."""
    w = int(len(data) * warm)
    mean, std = data[:w].mean(0), data[:w].std(0)
    std = np.where(std > 0, std, 1.0)
    return (data - mean) / std, mean, std


def protocol_scores(predicted: np.ndarray, obs: np.ndarray, warm: float, target: int) -> dict:
    """MSE over the online part: rows from the end of the warm-up to the last but one."""
    w = int(len(obs) * warm)
    square = (predicted[w:-1] - obs[w + 1 :]) ** 2
    still = ((obs[w:-1] - obs[w + 1 :]) ** 2).mean()
    return {
        "mse": float(square.mean()),
        "mse target": float(square[:, target].mean()),
        "ratio to persistence": float(square.mean() / still) if still else float("nan"),
        "rows scored": len(square),
    }


def make_model(system: str, n_obs: int, seed: int):
    s = SETTINGS[system]
    if system == "persistence":
        return ev.Persistence()
    if system.startswith("rls"):
        return ev.LinearAR(n_obs, **s)
    if system == "kalman":
        return Kalman(n_obs, **s, tool=True)
    if system in ("gru", "lstm"):
        return OnlineRNN(n_obs, kind=system, **s, seed=seed)
    if system == "router":
        from basic_units import models
        from basic_units.utils.config import load_config
        from basic_units.utils.repro import seed_everything

        cfg = load_config(s["config"], [])
        seed_everything(seed)
        return models.build(cfg["model"], cfg, n_obs)
    raise ValueError(f"unknown system {system!r}")


def run_protocol(
    path: Path,
    system: str,
    target: str,
    seed: int,
    univariate: bool = False,
    warm: float = 0.25,
    pipeline=None,
) -> dict:
    """One system on one series. `pipeline` (for chronos) defaults to loading SETTINGS' model."""
    data, names = load_csv(Path(path), target, univariate)
    obs, _, _ = normalise(data, warm)
    obs = obs.astype(np.float32)
    began = time.perf_counter()
    if system == "chronos":
        s = SETTINGS["chronos"]
        pipe = pipeline or load_chronos(s["model"])
        predictor = ChronosPredictor(pipe, s["context"], s["batch"], multivariate=not univariate)
        predicted = predictor.predict_all(obs, start=int(len(obs) * warm))
    else:
        torch.set_num_threads(1)
        model = make_model(system, obs.shape[1], seed)
        predicted = np.array([model.step(o) for o in obs], dtype=np.float64)
    ms = 1000 * (time.perf_counter() - began) / len(obs)
    head = {"system": system, "data": Path(path).name, "channels": len(names), "seed": seed}
    return head | {"ms per step": ms} | protocol_scores(predicted, obs, warm, len(names) - 1)
