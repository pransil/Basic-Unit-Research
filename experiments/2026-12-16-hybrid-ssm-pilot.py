"""P2 pilot: state-space units driven by innovations, alone, on the channels that hold the error left.

    uv run --no-sync python experiments/2026-12-16-hybrid-ssm-pilot.py <first seed> <seeds> [systems]

World: configs/units.yaml (the shift world), 50,000 steps, second half scored as eval does (excess
error: 0 = oracle, 1 = predicting the mean). Each system predicts some channels on its own, from
the whole observation, outside the router:

rule        RuleUnit (Kalman filter over dictionary weights) on echo and regime
switch      the same, inside a two-mode filter: "hold" (a Wiener level) or "rule", which learns only
            as far as it is the mode in charge (its responsibility, from the innovations)
periodic    PeriodicUnit on the three shifting channels
ideal       the ideal observer of shift.py without a signal, on the shifting channels (a floor)
lstm        online LSTM, 128 units, window 16, lr 3e-4 (the baseline panel's setting), all channels
hybrid      the same LSTM inside the dual-level paper's hybrid exponential state-space model, trained
            by the Kalman innovation likelihood (eq. 9, 34-35): see `HybridLSTM` for why, one step
            ahead, that is the LSTM's mean with a learned variance per channel

Besides excess error it reports, where a system gives a variance, bits per step (Gaussian code length)
and calibration: mean normalised innovation squared (1 = honest) and the share of targets inside the
90% interval. Results go to a run directory (utils/runs.py) as results.json.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from torch import nn

from basic_units.baselines import OnlineRNN
from basic_units.units.predict import VAR_FLOOR
from basic_units.units.ssm import PeriodicUnit, RuleUnit
from basic_units.utils.config import load_config
from basic_units.utils.runs import new_run_dir
from basic_units.world.generator import generate
from basic_units.world.shift import SHIFTING, ideal_without_signal

STEPS = 50_000
Z90 = 1.6449


def stream(seed: int):
    cfg = load_config("configs/units.yaml", [f"world.steps={STEPS}"])
    return cfg, generate(cfg["world"], seed)


def scores(mean: np.ndarray, var: np.ndarray | None, s, c: int) -> dict[str, float]:
    """mean[t], var[t] predict obs[t + 1]; second half."""
    h = len(s.obs) // 2
    y = s.obs[h + 1 :, c].astype(float)
    m = mean[h:-1]
    mine, best = ((m - y) ** 2).mean(), ((s.oracle[h:-1, c] - y) ** 2).mean()
    out = {"excess": float((mine - best) / y.var())}
    if var is not None:
        v = np.maximum(var[h:-1], VAR_FLOOR)
        z2 = (y - m) ** 2 / v
        out["bits"] = float((0.5 * np.log(2 * np.pi * v) + z2 / 2).mean() / np.log(2))
        out["nis"] = float(z2.mean())
        out["cover90"] = float((z2 < Z90**2).mean())
    return out


# ---------------------------------------------------------------- systems


class SwitchingRule:
    """Two modes per target: hold (y' = y + N(0, r_hold)) or rule (the RuleUnit's prediction). A
    hidden Markov chain over the modes, read from each mode's innovation; the rule learns from a step
    as far as it was in charge then (the focus of RuleUnit)."""

    def __init__(self, n_obs: int, targets: list[int], hazard: float = 1e-3):
        self.rule, self.targets = RuleUnit(n_obs, targets), np.asarray(targets)
        n = len(targets)
        self.p_rule, self.r_hold = np.full(n, 0.5), np.full(n, 1e-2)
        self._sw, self._steps = np.full(n, hazard * 1000), np.full(n, 1000.0)
        self._last, self._pred = None, None

    def step(self, obs: np.ndarray):
        y = obs[self.targets]
        if self._pred is not None:
            m, v = self._pred
            h = self._sw / self._steps
            prior = self.p_rule * (1 - h) + (1 - self.p_rule) * h
            l_rule = np.exp(-((y - m) ** 2) / (2 * v)) / np.sqrt(v)
            d_hold = (y - self._last) ** 2
            l_hold = np.exp(-d_hold / (2 * self.r_hold)) / np.sqrt(self.r_hold)
            dens = prior * l_rule + (1 - prior) * l_hold + 1e-300
            post = prior * l_rule / dens
            self._sw = (
                self._sw * (1 - 1e-4)
                + (self.p_rule * h * l_hold + (1 - self.p_rule) * h * l_rule) / dens
            )
            self._steps = self._steps * (1 - 1e-4) + 1
            self.r_hold += 0.01 * (1 - post) * (np.maximum(d_hold, 1e-6) - self.r_hold)
            self.p_rule = post
            focus = np.ones(len(obs))
            focus[self.targets] = post
            self.rule.focus = focus
        p = self.rule.step(obs)
        self._last = y.copy()
        self._pred = (p.mean, p.var)
        h = self._sw / self._steps
        prior = self.p_rule * (1 - h) + (1 - self.p_rule) * h
        mean = prior * p.mean + (1 - prior) * y
        var = prior * (p.var + p.mean**2) + (1 - prior) * (self.r_hold + y**2) - mean**2
        return mean, np.maximum(var, VAR_FLOOR)


class HybridLSTM(OnlineRNN):
    """The hybrid exponential model of the dual-level paper (eq. 36-38), one step ahead.

    State [x1, level]; the LSTM gives the prior mean of x1, the level follows a2 = [0, 1]. The
    covariance recursion P- = A P A' + Q, P = P- - K S K' does not depend on the data, so S_k goes to
    a fixed S(theta) within a few steps (checked in `riccati_check`): one step ahead the model is the
    LSTM's mean with a variance per channel, and its training loss, the innovation likelihood (eq.
    9), is the squared error weighted by 1/S plus log S. That is what is trained here: one learned
    log-variance per channel, jointly with the LSTM, by the Gaussian negative log-likelihood."""

    def __init__(self, n_obs: int, hidden: int, window: int, lr: float, seed: int):
        super().__init__(n_obs, "lstm", hidden, window, lr, seed)
        self.log_s = nn.Parameter(torch.zeros(n_obs))
        self._optimiser.add_param_group({"params": [self.log_s]})

    def step(self, obs):
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        if self._inputs:
            targets = torch.stack([*self._inputs[1:], x])
            err = self._run(self._inputs) - targets
            loss = (0.5 * self.log_s + 0.5 * err**2 * torch.exp(-self.log_s)).mean()
            self._optimiser.zero_grad()
            loss.backward()
            self._optimiser.step()
        self._inputs.append(x)
        if len(self._inputs) > self.window:
            with torch.no_grad():
                _, self._start = self.rnn(self._inputs.pop(0)[None, None, :], self._start)
        with torch.no_grad():
            mean = self._run(self._inputs)[-1].numpy().astype(np.float64)
            return mean, np.exp(self.log_s.detach().numpy().astype(np.float64))


def riccati_check(seed: int = 0) -> dict[str, float]:
    """For random parameters of the hybrid exponential model (eq. 30-31), steps until S_k is within
    1e-6 of its limit: the variance does not depend on the data."""
    rng, worst = np.random.default_rng(seed), 0
    for _ in range(100):
        lam, q1, q2, r = np.exp(rng.uniform(-3, 1, 4))
        e = np.exp(-lam)
        a = np.array([[e, 1 - e], [0, 1]])
        q = np.array([[q1 * (1 - e**2) / (2 * lam) + q2, q2], [q2, q2]])
        p, ss = np.eye(2), []
        for _ in range(500):
            p = a @ p @ a.T + q
            s = p[0, 0] + r
            ss.append(s)
            k = p[:, 0] / s
            p = p - np.outer(k, k) * s
        ss = np.array(ss)
        worst = max(worst, int(np.argmax(np.abs(ss - ss[-1]) < 1e-6 * ss[-1])))
    return {"riccati/steps to steady S, worst of 100": worst}


# ---------------------------------------------------------------- one seed, one system


def run(seed: int, system: str) -> dict[str, float]:
    cfg, s = stream(seed)
    g, n_obs = s.groups, s.obs.shape[1]
    echo, regime = g["echo"].start, g["regime"].start
    shifting = [g[n].start for n in SHIFTING]
    out, t0 = {"seed": seed, "system": system}, time.time()
    if system == "rule":
        unit = RuleUnit(n_obs, [echo, regime])
        ps = [unit.step(o) for o in s.obs]
        mean, var = np.array([p.mean for p in ps]), np.array([p.var for p in ps])
        for i, (name, c) in enumerate((("echo", echo), ("regime", regime))):
            out |= {f"{name}/{k}": v for k, v in scores(mean[:, i], var[:, i], s, c).items()}
        out["echo/rule"] = unit.rule(0, top=3)
        out["gates"] = [int(x) for x in unit.gates]
    elif system == "switch":
        unit = SwitchingRule(n_obs, [echo, regime])
        ps = [unit.step(o) for o in s.obs]
        mean, var = np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
        for i, (name, c) in enumerate((("echo", echo), ("regime", regime))):
            out |= {f"{name}/{k}": v for k, v in scores(mean[:, i], var[:, i], s, c).items()}
        out["regime/rule"] = unit.rule.rule(1, top=3)
    elif system == "periodic":
        unit = PeriodicUnit(len(shifting))
        ps, high = [], []
        for o in s.obs[:, shifting]:
            ps.append(unit.step(o))
            high.append(unit.high.copy())
        mean, var = np.array([p.mean for p in ps]), np.array([p.var for p in ps])
        for i, (name, c) in enumerate(zip(SHIFTING, shifting, strict=True)):
            out |= {f"{name}/{k}": v for k, v in scores(mean[:, i], var[:, i], s, c).items()}
            out[f"{name}/period"] = int(unit.periods[unit.belief[i].argmax()])
        out |= relock(np.array(high), mean, s, shifting)
    elif system == "ideal":
        sc = cfg["world"]["extra"]["shift"]
        for name, c in zip(SHIFTING, shifting, strict=True):
            p = ideal_without_signal(s.obs[:, c], s.oracle[:, c], s.needed[name], sc)
            out |= {f"{name}/{k}": v for k, v in scores(p, None, s, c).items()}
    elif system in ("lstm", "hybrid"):
        torch.set_num_threads(1)
        settings = {"hidden": 128, "window": 16, "lr": 3e-4, "seed": seed}
        if system == "lstm":
            net = OnlineRNN(n_obs, "lstm", **settings)
            mean, var = np.array([net.step(o) for o in s.obs]), None
        else:
            net = HybridLSTM(n_obs, **settings)
            ps = [net.step(o) for o in s.obs]
            mean, var = np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
        for name in ("echo", "regime", *SHIFTING):
            c = g[name].start
            v = None if var is None else var[:, c]
            out |= {f"{name}/{k}": x for k, x in scores(mean[:, c], v, s, c).items()}
    else:
        raise ValueError(system)
    out["seconds"] = time.time() - t0
    out["ms per step"] = 1000 * out["seconds"] / STEPS
    return out


def relock(high: np.ndarray, mean: np.ndarray, s, shifting) -> dict[str, float]:
    """Excess over the oracle by steps since the sequence returns, second half, mean over the three
    channels, in units of the channel's variance; and steps until the unit's chance of the high gain
    passes 0.5 (median)."""
    h, out = len(s.obs) // 2, {}
    windows = {"1": (0, 1), "2-3": (1, 3), "4-6": (3, 6), "7-12": (6, 12), "13-25": (12, 25)}
    acc = {k: [] for k in windows}
    lags = []
    for i, (name, c) in enumerate(zip(SHIFTING, shifting, strict=True)):
        leads = s.needed[name] == 2  # LINEAR: the sequence leads at t + 1
        starts = np.flatnonzero(leads[1:] & ~leads[:-1]) + 1
        err = np.zeros(len(s.obs))
        err[:-1] = (mean[:-1, i] - s.obs[1:, c]) ** 2 - (s.oracle[:-1, c] - s.obs[1:, c]) ** 2
        err /= s.obs[h:, c].var()
        for st in starts[starts > h]:
            for k, (a, b) in windows.items():
                acc[k].extend(err[st + a : st + b])
            after = np.flatnonzero(high[st : st + 60, i] > 0.5)
            lags.append(after[0] if len(after) else 60)
    out |= {f"relock/after {k}": float(np.mean(v)) for k, v in acc.items()}
    out["relock/median steps to high > 0.5"] = float(np.median(lags))
    return out


def main(argv: list[str]) -> None:
    first, n = int(argv[0]), int(argv[1])
    systems = (
        argv[2].split(",")
        if len(argv) > 2
        else ["rule", "switch", "periodic", "ideal", "lstm", "hybrid"]
    )
    jobs = [(seed, sy) for seed in range(first, first + n) for sy in systems]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(run, *zip(*jobs, strict=True)))
    d = new_run_dir("hybrid-ssm-pilot", first)
    result = {"riccati": riccati_check(), "rows": rows}
    (d / "results.json").write_text(json.dumps(result, indent=1, default=str))
    print(d)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(result["riccati"])


if __name__ == "__main__":
    main(sys.argv[1:])
