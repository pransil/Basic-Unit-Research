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
`uv run --with chronos-forecasting ...` (3.0 or later), and the model from Hugging Face: by default
"amazon/chronos-3-mini", or any other Chronos model named in $CHRONOS_MODEL (e.g. amazon/chronos-2). An s3:// model also needs `--with boto3 --with requests`, which
chronos does not install. This module only needs an object with its
`predict_quantiles(inputs, prediction_length, quantile_levels)`.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import os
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
    # Chronos-3 mini (46M): Amazon's card calls it more accurate than Chronos-2 on fev-bench, GIFT-Eval
    # and TIME (self-reported) and suited to CPUs; $CHRONOS_MODEL picks another, e.g. amazon/chronos-2
    "chronos": {
        "model": os.environ.get("CHRONOS_MODEL", "amazon/chronos-3-mini"),
        "context": 512,
        "batch": 64,
    },
    # main.py and run.sh of the OneNet fork; `root` from $ONENET_ROOT
    "onenet": {"seq_len": 60, "lr": 1e-3, "lr_w": 1e-3, "lr_bias": 1e-3, "epochs": 3},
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


CHRONOS_FLAGS = "--with chronos-forecasting --with boto3 --with requests"


def load_chronos(model: str):
    """The pipeline, on the CPU. Needs chronos-forecasting, and boto3 and requests for an s3://
    model. A missing one is named before anything is downloaded."""
    import importlib

    needed = ["chronos", *(["boto3", "requests"] if str(model).startswith("s3://") else [])]
    for name in needed:
        try:
            importlib.import_module(name)
        except ImportError as e:
            raise ImportError(
                f"{name} is not installed: run with `uv run {CHRONOS_FLAGS} ...`"
            ) from e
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
    if system == "onenet":
        root = os.environ.get("ONENET_ROOT", "")
        settings = {k: v for k, v in s.items() if k != "epochs"}
        return OneNetPredictor(n_obs, Path(root), **settings, seed=seed)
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
    elif system == "onenet":  # its protocol: train offline on the warm-up, then online
        torch.set_num_threads(1)
        model, w = make_model(system, obs.shape[1], seed), int(len(obs) * warm)
        model.pretrain(obs[:w], epochs=SETTINGS["onenet"]["epochs"], seed=seed)
        model.warm(obs[:w])
        predicted = np.zeros(obs.shape)
        predicted[w:] = [model.step(o) for o in obs[w:]]
    else:
        torch.set_num_threads(1)
        model = make_model(system, obs.shape[1], seed)
        predicted = np.array([model.step(o) for o in obs], dtype=np.float64)
    ms = 1000 * (time.perf_counter() - began) / len(obs)
    head = {"system": system, "data": Path(path).name, "channels": len(names), "seed": seed}
    return head | {"ms per step": ms} | protocol_scores(predicted, obs, warm, len(names) - 1)


# ---------------------------------------------------------------- OneNet (Zhang et al., NeurIPS 2023)

# OneNet needs einops and pandas (`uv run --with einops --with pandas`). Other names it imports
# at the top of files whose functions we never call (data loading,
# plotting, logging). Where a module is not installed, an empty stand-in lets the import go through;
# the stand-ins are taken out of sys.modules again straight after, so nothing else sees them.
_ONLY_IMPORTED = {
    "sklearn": [],
    "sklearn.preprocessing": ["StandardScaler"],
    "torchvision": ["transforms"],
    "wandb": [],
    "numexpr": [],
    "tqdm": ["tqdm"],
}
MARKS = 7  # time features OneNet expects per step (timeenc=2); ours are all zero


def _onenet_class(root: Path):
    """OneNet's own `Exp_TS2VecSupervised` from exp/exp_onenet_fsnet.py, unchanged."""
    import importlib
    import sys
    import types

    root = Path(root).resolve()
    if not (root / "exp" / "exp_onenet_fsnet.py").exists():
        raise FileNotFoundError(f"no OneNet checkout at {root} (exp/exp_onenet_fsnet.py)")
    importlib.import_module("pandas")  # before any stand-in: pandas looks for some of them
    stubs = []
    for name, names in _ONLY_IMPORTED.items():
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.__path__ = []
            for attr in names:
                setattr(stub, attr, None)
            sys.modules[name] = stub
            stubs.append(name)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("exp.exp_onenet_fsnet")
    finally:
        for name in stubs:
            del sys.modules[name]
    if not isinstance(module.TSEncoder, functools.partial):
        # FSNet's layers default to cuda:0 unless told a device; `net` never tells them
        module.TSEncoder = functools.partial(module.TSEncoder, device=torch.device("cpu"))
    return module.Exp_TS2VecSupervised


class OneNetPredictor:
    """OneNet (the FSNet variant, `--method onenet_fsnet`) as a next-step predictor, on the CPU.

    Two FSNet encoders, one across time and one across channels, mixed by a weight per channel
    that is learned online (online convex programming) plus a bias from a small network. The
    learning steps are OneNet's own `_ol_one_batch`, with batch 1 and prediction length 1, as in
    its online phase. Settings default to its `main.py` and `run.sh` (seq_len 60, lr 1e-3).

    Differences from the paper's runs: the time features are zeros (our worlds have no dates), and
    `pretrain` trains for a fixed number of epochs on the warm-up, without its validation split and
    early stopping. Before `seq_len` steps have been seen, it predicts the last observation.
    """

    def __init__(
        self,
        n_obs: int,
        root: Path,
        seq_len: int = 60,
        lr: float = 1e-3,
        lr_w: float = 1e-3,
        lr_bias: float = 1e-3,
        n_inner: int = 1,
        seed: int = 0,
    ):
        from argparse import Namespace

        exp = _onenet_class(root)
        args = Namespace(
            online_learning="full", n_inner=n_inner, opt="adam", individual=1,
            seq_len=seq_len, label_len=0, pred_len=1, enc_in=n_obs, c_out=n_obs,
            finetune=False, features="M", learning_rate=lr, learning_rate_w=lr_w,
            learning_rate_bias=lr_bias, use_gpu=False, gpu=0, use_multi_gpu=False, devices="0",
            use_amp=False, lradj="type1",
        )  # fmt: skip
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.exp = exp(args)
            self._rng = torch.get_rng_state()  # OneNet's dropout draws from it; kept apart
        self.n_obs, self.seq_len, self.args = n_obs, seq_len, args
        self.exp.opt = torch.optim.AdamW(self.exp.model.parameters(), lr=lr)
        self.exp.opt_bias = torch.optim.Adam(self.exp.decision.parameters(), lr=lr_bias)
        self._start_online()
        self._past: list[np.ndarray] = []
        self.params = sum(p.numel() for p in self.exp.model.parameters())

    def _start_online(self) -> None:
        """What OneNet's `test` does before its online phase: a fresh mixing weight and bias."""
        e = self.exp
        e.weight = torch.zeros(self.n_obs, requires_grad=True)
        e.bias = torch.zeros(self.n_obs)
        e.opt_w = torch.optim.Adam([e.weight], lr=self.args.learning_rate_w)
        e.model.eval()

    @contextlib.contextmanager
    def _own_rng(self):
        """OneNet draws dropout masks from torch's global generator. This predictor keeps a
        generator state of its own, so two of them with one seed give the same numbers."""
        with torch.random.fork_rng():
            torch.set_rng_state(self._rng)
            yield
            self._rng = torch.get_rng_state()

    def _marks(self, n: int) -> torch.Tensor:
        return torch.zeros(1, n, MARKS)

    def pretrain(self, obs: np.ndarray, epochs: int = 3, batch_size: int = 32, seed: int = 0):
        """OneNet's offline training loop on windows of `obs` (the warm-up part), then the reset
        that comes before its online phase. The learning rate halves after each epoch (lradj
        type1), as in its `train`."""
        e, n = self.exp, self.seq_len
        obs = torch.as_tensor(np.asarray(obs, np.float32))
        starts = np.arange(len(obs) - n)
        rng = np.random.default_rng(seed)
        e.model.train()
        with self._own_rng():
            self._epochs(obs, starts, rng, epochs, batch_size)
        self._start_online()

    def _epochs(self, obs, starts, rng, epochs: int, batch_size: int) -> None:
        from utils.tools import adjust_learning_rate

        e, n, mse = self.exp, self.seq_len, nn_mse
        for epoch in range(epochs):
            rng.shuffle(starts)
            for i in range(0, len(starts) - batch_size + 1, batch_size):  # drop_last, as in train
                s = starts[i : i + batch_size]
                x = torch.stack([obs[j : j + n] for j in s])
                y = torch.stack([obs[j + n : j + n + 1] for j in s])
                b = len(s)
                e.opt.zero_grad()
                pred, true, _, _ = e._process_one_batch(
                    None, x, y, torch.zeros(b, n, MARKS), torch.zeros(b, 1, MARKS)
                )
                loss = mse(pred[0], true) + mse(pred[1], true)
                loss.backward()
                e.opt.step()
                e.model.store_grad()
            adjust_learning_rate(e.opt, epoch + 1, self.args)

    def warm(self, obs: np.ndarray) -> None:
        """Take the last `seq_len` steps of `obs` as the past, without learning from them (they
        were just trained on), so that the next `step` learns from its first new target."""
        self._past = [np.asarray(o, np.float32) for o in obs[-self.seq_len :]]

    def _predict(self) -> np.ndarray:
        """The prediction `_ol_one_batch` makes first, before it learns: same weights, same rule."""
        e, d = self.exp, self.n_obs
        x = torch.as_tensor(np.stack(self._past[-self.seq_len :]))[None]
        with torch.no_grad():
            w = torch.sigmoid(e.weight.view(1, 1, -1) + e.bias.view(-1, 1, d)).view(1, d)
            out, _, _ = e.model.forward_weight(x, self._marks(self.seq_len), w, 1 - w)
        return out[0].numpy().astype(np.float64)

    def step(self, obs: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        obs = np.asarray(obs, np.float32)
        if len(self._past) >= self.seq_len:  # learn from the step that has just arrived
            x = torch.as_tensor(np.stack(self._past[-self.seq_len :]))[None]
            y = torch.as_tensor(obs)[None, None]
            with self._own_rng():
                self.exp._ol_one_batch(None, x, y, self._marks(self.seq_len), self._marks(1))
        self._past.append(obs)
        self._past = self._past[-self.seq_len :]
        if len(self._past) < self.seq_len:
            return obs.astype(np.float64)
        return self._predict()


def nn_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b) ** 2).mean()
