"""The six new units, each on the probe world it should win, against simple baselines and the oracle.

    uv run python experiments/2026-12-14-new-units.py lookup   ball, and the full world
    uv run python experiments/2026-12-14-new-units.py bank     decay bank on delays of 3 to 3,000
    uv run python experiments/2026-12-14-new-units.py change   changepoint detector on a jumping level
    uv run python experiments/2026-12-14-new-units.py counts   counting model on motifs
    uv run python experiments/2026-12-14-new-units.py hazard   hazard unit, with and without omissions
    uv run python experiments/2026-12-14-new-units.py pairer   which cue goes with which effect
    uv run python experiments/2026-12-14-new-units.py all

Each prints a table of mean ± sd over seeds and writes results.json to a run dir outside git.
Results and conclusions: experiments/2026-12-14-new-units.md.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from basic_units.eval import LinearAR
from basic_units.units.change import ChangeDetector
from basic_units.units.counts import CountModel
from basic_units.units.decay_bank import DecayBank, log_taus
from basic_units.units.hazard import HazardUnit
from basic_units.units.lookup import LookupTable
from basic_units.units.pairer import Pairer
from basic_units.units.predict import Prediction, gaussian_bits
from basic_units.units.symbols import Symbolizer
from basic_units.units.timer import Timer
from basic_units.utils.config import load_config
from basic_units.utils.runs import new_run_dir
from basic_units.world import probes
from basic_units.world.generator import generate

WORKERS = 4


def _pool(fn, args):
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        return list(pool.map(fn, args))


def summarize(rows: list[dict]) -> dict:
    out = {}
    for key in rows[0]:
        v = np.array([r[key] for r in rows], float)
        v = v[np.isfinite(v)]
        out[key] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))
    return out


def show(title: str, summary: dict) -> None:
    print(f"\n## {title}")
    for key, (m, s, n) in summary.items():
        print(f"{key:58} {m:10.4f} ± {s:.4f}  (n={n})")


class Persist:
    def __init__(self):
        self.last = None

    def step(self, obs):
        self.last = np.asarray(obs, float)
        return Prediction(self.last.copy(), np.ones_like(self.last))


class Mean:
    """Running mean and variance, a rate that starts at 1/n: the 'predict the mean' baseline."""

    def __init__(self, rate=0.0):
        self.rate, self.n, self.m, self.v = rate, 0, None, None

    def step(self, obs):
        x = np.asarray(obs, float)
        self.n += 1
        r = max(self.rate, 1 / self.n)
        if self.m is None:
            self.m, self.v = x.copy(), np.ones_like(x)
        else:
            d = x - self.m
            self.m += r * d
            self.v += r * (d * d - self.v)
        return Prediction(self.m.copy(), self.v.copy())


class Linear:
    """LinearAR with a running residual variance, so it can be scored in bits."""

    def __init__(self, n, order, ridge=1.0):
        self.ar, self.v, self.p, self.n = LinearAR(n, order, ridge), np.ones(n), None, 0

    def step(self, obs):
        x = np.asarray(obs, float)
        if self.p is not None:
            self.n += 1
            self.v += max(0.001, 1 / self.n) * ((x - self.p) ** 2 - self.v)
        self.p = self.ar.step(x)
        return Prediction(self.p.copy(), self.v.copy())


def run_model(model, obs, cols=None):
    means, vars_ = [], []
    for o in obs:
        p = model.step(o)
        means.append(p.mean if cols is None else p.mean[cols])
        vars_.append(p.var if cols is None else p.var[cols])
    return np.array(means), np.array(vars_)


def scores(mean, var, target, rows) -> tuple[float, float]:
    """MSE summed over channels, and Gaussian bits per step, over `rows` (prediction rows)."""
    mse = float(((mean[rows] - target[rows]) ** 2).sum(1).mean())
    bits = np.mean([gaussian_bits(target[t], Prediction(mean[t], var[t])) for t in rows])
    return mse, float(bits)


# --- 1. lookup ---------------------------------------------------------------------------------


def lookup_ball(seed: int) -> dict:
    w = probes.ball(4000, seed)
    r = w.groups["retina"]
    obs, target = w.obs[:, r].astype(float), w.obs[1:, r].astype(float)
    models = {
        "persistence": Persist(),
        "linear, 2 steps": Linear(16, 2),
        "lookup, last 1 cell": LookupTable(16, Symbolizer(r, None), history=1),
        "lookup, last 2 cells": LookupTable(16, Symbolizer(r, None), history=2),
    }
    out = {}
    for name, m in models.items():
        mean, var = run_model(m, obs)
        mean, var = mean[:-1], var[:-1]
        for label, rows in {"steps 0-99": range(0, 100), "steps 1000+": range(1000, 3999)}.items():
            mse, bits = scores(mean, var, target, rows)
            out[f"{name} | {label} | MSE"] = mse
            out[f"{name} | {label} | bits"] = bits
    return out


def lookup_world(seed: int) -> dict:
    cfg = copy.deepcopy(load_config(probes.BASE)["world"])
    cfg["steps"] = 20000
    w = generate(cfg, seed)
    n = w.obs.shape[1]
    obs, target = w.obs.astype(float), w.obs[1:].astype(float)
    r, lamps = w.groups["retina"], w.groups["lamps"]
    models = {
        "linear, 4 steps": Linear(n, 4),
        "lookup, cell only, last 2": LookupTable(n, Symbolizer(r, None), history=2),
        "lookup, cell only, last 4": LookupTable(n, Symbolizer(r, None), history=4),
        "lookup, cell + lamps, last 2": LookupTable(n, Symbolizer(r, lamps), history=2),
        "lookup, cell + lamps, last 4": LookupTable(n, Symbolizer(r, lamps), history=4),
    }
    out, half = {}, range(10000, 19999)
    oracle = float(
        ((w.oracle[:-1][half.start : half.stop] - target[half.start : half.stop]) ** 2)
        .sum(1)
        .mean()
    )
    for name, m in models.items():
        mean, var = run_model(m, obs)
        for group, sl in {"retina": r, "lamps": lamps, "all": slice(0, n)}.items():
            err = (
                ((mean[:-1][half.start : half.stop, sl] - target[half.start : half.stop, sl]) ** 2)
                .sum(1)
                .mean()
            )
            orc = (
                (
                    (w.oracle[:-1][half.start : half.stop, sl] - target[half.start : half.stop, sl])
                    ** 2
                )
                .sum(1)
                .mean()
            )
            out[f"{name} | {group} | MSE / oracle"] = float(err / orc)
        if hasattr(m, "__len__"):
            out[f"{name} | contexts"] = len(m)
    out["oracle | all | MSE"] = oracle
    return out


def lookup() -> dict:
    a = summarize(_pool(lookup_ball, range(10)))
    show("lookup on the ball (16 retina channels), 10 seeds", a)
    b = summarize(_pool(lookup_world, range(5)))
    show("lookup on the full world (27 channels), second half of 20,000 steps, 5 seeds", b)
    return {"ball": a, "world": b}


# --- 2. decay bank -----------------------------------------------------------------------------

STEPS = {3: 20000, 30: 30000, 300: 100000, 3000: 300000}


def bank_one(args) -> dict:
    mean, seed = args
    w = probes.delays(STEPS[mean], [float(mean)], seed, distractors=2)
    obs = w.obs.astype(float)
    eff = obs[1:, 1]
    half = len(eff) // 2
    rows = slice(half, len(eff))
    v = eff[rows].var()

    def skill(p):
        return float(1 - ((p[:-1][rows] - eff[rows]) ** 2).mean() / v)

    def bits_saved(p):
        """Bits per effect event saved against the base rate, scoring p as a chance."""
        rate = eff[:half].mean()
        c = np.clip(p[:-1][rows], 1e-6, 1 - 1e-6)
        e = eff[rows] > 0.5
        ours = -(np.log2(np.where(e, c, 1 - c))).sum()
        base = -(np.log2(np.where(e, rate, 1 - rate))).sum()
        return float((base - ours) / max(e.sum(), 1))

    out = {}
    preds = {"oracle": w.chance[:, 1]}
    preds["linear, 8 steps"] = run_model(Linear(4, 8), obs, cols=1)[0]
    t0 = time.time()
    bank = DecayBank(4, taus=log_taus(1, 10000, 16), targets=[1], order=3)
    preds["decay bank, 16 taus x 3 stages, all 4 channels"] = run_model(bank, obs, cols=0)[0]
    out["decay bank | seconds per 1,000 steps"] = 1000 * (time.time() - t0) / len(obs)
    preds["hazard unit, told the pair"] = run_model(HazardUnit(0, 1), obs, cols=0)[0]
    for name, p in preds.items():
        out[f"{name} | skill"] = skill(np.asarray(p, float))
        if name != "linear, 8 steps":
            out[f"{name} | bits saved per event"] = bits_saved(np.asarray(p, float))
    return {f"delay {mean} | {k}": val for k, val in out.items()}


def bank() -> dict:
    out = {}
    for mean in (3, 30, 300, 3000):
        seeds = 5 if mean < 3000 else 4
        s = summarize(_pool(bank_one, [(mean, s) for s in range(seeds)]))
        show(f"decay bank, mean delay {mean}, 2 distractors, second half", s)
        out[str(mean)] = s
    return out


# --- 3. change ---------------------------------------------------------------------------------


def change_one(args) -> dict:
    hazard, seed = args
    w = probes.change(20000, seed, hazard=hazard, jump=1.0, noise=0.5)
    obs, target = w.obs, w.obs[1:]
    models = {
        "persistence": Persist(),
        "running mean, rate 0.01": Mean(0.01),
        "running mean, rate 0.05": Mean(0.05),
        "running mean, rate 0.2": Mean(0.2),
        "changepoint detector": ChangeDetector(1, hazard=hazard, max_run=500),
    }
    rows = range(500, len(target))
    out = {}
    signal = None
    for name, m in models.items():
        t0 = time.time()
        means, vars_, sig = [], [], []
        for o in obs:
            p = m.step(o)
            means.append(p.mean)
            vars_.append(p.var)
            if isinstance(m, ChangeDetector):
                sig.append((m.change_prob(), m.run_length()))
        means, vars_ = np.array(means)[:-1], np.array(vars_)[:-1]
        mse, bits = scores(means, vars_, target, rows)
        level_err = float(((means[rows.start :, 0] - w.level[1:][rows.start :]) ** 2).mean())
        out[f"{name} | MSE of the next observation"] = mse
        out[f"{name} | MSE of the level"] = level_err
        out[f"{name} | bits"] = bits
        if sig:
            signal = np.array(sig)
            out[f"{name} | seconds per 1,000 steps"] = 1000 * (time.time() - t0) / len(obs)
    out["oracle (knows the level) | MSE of the next observation"] = 0.25 + hazard * 1.0
    # detection: within 50 steps of a change, the most likely run length says it began at most 3
    # steps before the change (so the detector dates the new regime from about then)
    signal, run = signal[:, 0], signal[:, 1]
    delays_, missed = [], 0
    big = [c for c in w.changes if c > 500 and abs(w.level[c] - w.level[c - 1]) > 1.0]
    for c in big:
        since = np.arange(50)
        hit = np.flatnonzero(run[c : c + 50] <= since[: len(run[c : c + 50])] + 3)
        if len(hit):
            delays_.append(hit[0])
        else:
            missed += 1
    near = np.zeros(len(signal), bool)
    for c in w.changes:
        near[max(c - 5, 0) : c + 50] = True
    alarms = np.flatnonzero((signal > 0.5) & ~np.roll(signal > 0.5, 1) & ~near)
    out["detector | steps to signal a jump over 2 sd of noise"] = (
        float(np.median(delays_)) if delays_ else np.nan
    )
    out["detector | share of such jumps missed"] = missed / max(len(big), 1)
    out["detector | false alarms per 10,000 steps"] = 1e4 * len(alarms) / len(signal)
    return {f"hazard 1/{round(1 / hazard)} | {k}": v for k, v in out.items()}


def change() -> dict:
    out = {}
    for hazard in (1 / 200, 1 / 1000):
        s = summarize(_pool(change_one, [(hazard, s) for s in range(8)]))
        show(f"changepoint detector, change every {round(1 / hazard)} steps on average, 8 seeds", s)
        out[str(round(1 / hazard))] = s
    return out


# --- 4. counts ---------------------------------------------------------------------------------


def counts_one(args) -> dict:
    noise, seed = args
    w = probes.motifs(20000, seed, noise=noise)
    obs, target = w.obs, w.obs[1:]
    lamps = slice(0, 3)
    models = {
        "linear, 4 steps": Linear(3, 4),
        "lookup, last 4 symbols": LookupTable(3, Symbolizer(None, lamps), history=4),
        "counting model, depth 4": CountModel(3, Symbolizer(None, lamps), depth=4),
        "counting model, depth 6": CountModel(3, Symbolizer(None, lamps), depth=6),
        "counting model, depth 4, 3 bins": CountModel(3, Symbolizer(None, lamps, bins=3), depth=4),
    }
    nxt_step, nxt_occ = w.step[1:], w.occurrence[1:]
    groups = {
        "inside, 1st occurrence": (nxt_step >= 1) & (nxt_occ == 0),
        "inside, 2nd": (nxt_step >= 1) & (nxt_occ == 1),
        "inside, 3rd-5th": (nxt_step >= 1) & (nxt_occ >= 2) & (nxt_occ <= 4),
        "inside, 6th on": (nxt_step >= 1) & (nxt_occ >= 5),
        "all, second half": np.arange(len(target)) >= len(target) // 2,
    }
    oracle = w.oracle[:-1]
    out = {}
    for name, m in models.items():
        mean, var = run_model(m, obs)
        mean, var = mean[:-1], var[:-1]
        sq = ((mean - target) ** 2).sum(1)
        for g, mask in groups.items():
            out[f"{name} | {g} | MSE"] = float(sq[mask].mean()) if mask.any() else np.nan
        rows = np.flatnonzero(groups["all, second half"])
        out[f"{name} | all, second half | bits"] = scores(mean, var, target, rows)[1]
    osq = ((oracle - target) ** 2).sum(1)
    for g, mask in groups.items():
        out[f"oracle | {g} | MSE"] = float(osq[mask].mean()) if mask.any() else np.nan
    return {f"noise {noise} | {k}": v for k, v in out.items()}


def counts() -> dict:
    out = {}
    for noise in (0.0, 0.1):
        s = summarize(_pool(counts_one, [(noise, s) for s in range(8)]))
        show(f"counting model on motifs, lamp noise {noise}, 8 seeds", s)
        out[str(noise)] = s
    return out


# --- 5. hazard ---------------------------------------------------------------------------------


def timer_chances(obs, cue, effect):
    """The repo's Timer, run per step as in the delays experiment (no omissions, no base rate)."""
    timer, since, out = Timer("mix"), None, np.zeros(len(obs))
    for t, o in enumerate(obs):
        if o[cue] > 0.5:
            since = t
        elif o[effect] > 0.5 and since is not None:
            timer.learn(t - since)
            since = None
        if since is not None and timer.expects():
            out[t] = timer.hazard(t - since)
    return out


def hazard_one(args) -> dict:
    mean, omit, seed = args
    steps = {30: 40000, 300: 150000}[mean]
    w = probes.delays(steps, [float(mean)], seed, omit=omit)
    obs = w.obs.astype(float)
    eff = obs[1:, 1] > 0.5
    half = len(eff) // 2
    rate = eff[:half].mean()

    def bits(p):
        c = np.clip(np.asarray(p, float)[:-1][half:], 1e-6, 1 - 1e-6)
        e = eff[half:]
        return -(np.log2(np.where(e, c, 1 - c))).sum()

    base = bits(np.full(len(obs), rate))
    preds = {
        "oracle": w.chance[:, 1],
        "timer (repo), per step": timer_chances(obs, 0, 1),
        "hazard unit": run_model(HazardUnit(0, 1), obs, cols=0)[0],
        "decay bank": run_model(
            DecayBank(2, taus=log_taus(1, 10000, 16), targets=[1], order=3), obs, cols=0
        )[0],
    }
    n_events = max(int(eff[half:].sum()), 1)
    out = {f"{k} | bits saved per effect": (base - bits(p)) / n_events for k, p in preds.items()}
    return {f"delay {mean}, omit {omit} | {k}": v for k, v in out.items()}


def hazard() -> dict:
    out = {}
    for mean in (30, 300):
        for omit in (0.0, 0.3):
            s = summarize(_pool(hazard_one, [(mean, omit, s) for s in range(5)]))
            show(f"hazard unit, mean delay {mean}, omitted share {omit}, second half, 5 seeds", s)
            out[f"{mean}-{omit}"] = s
    return out


# --- 6. pairer ---------------------------------------------------------------------------------


def pairer_one(args) -> dict:
    means, omit, distractors, steps, seed = args
    w = probes.delays(steps, [float(m) for m in means], seed, omit=omit, distractors=distractors)
    n = w.obs.shape[1]
    t0 = time.time()
    p = Pairer(n)
    crossed = {pair: None for pair in w.pairs}
    events = {pair: 0 for pair in w.pairs}
    for o in w.obs:
        p.step(o)
        for c, e in w.pairs:
            events[(c, e)] += int(o[e] > 0.5)
            if crossed[(c, e)] is None and (c, e) in p.pairs():
                crossed[(c, e)] = events[(c, e)]
    secs = time.time() - t0
    found = p.pairs()
    true = set(w.pairs)
    reverse = {(e, c) for c, e in w.pairs}
    out = {}
    for (c, e), m in zip(w.pairs, means, strict=True):
        out[f"pair at delay {m} | effects seen before accepted"] = (
            crossed[(c, e)] if crossed[(c, e)] is not None else np.nan
        )
        out[f"pair at delay {m} | found at the end"] = float((c, e) in found)
    out["accepted pairs with a distractor"] = sum(
        1 for c, e in found if c >= 2 * len(means) or e >= 2 * len(means)
    )
    out["accepted pairs that are neither true nor reversed"] = sum(
        1 for pr in found if pr not in true and pr not in reverse
    )
    out["seconds per 1,000 steps"] = 1000 * secs / steps
    return out


def pairer() -> dict:
    out = {}
    for label, means, omit, distractors, steps in [
        ("delays 30 and 300, 4 distractors", (30, 300), 0.0, 4, 60000),
        ("delays 30 and 300, 4 distractors, 30% omitted", (30, 300), 0.3, 4, 60000),
        ("delay 3000, 2 distractors", (3000,), 0.0, 2, 300000),
    ]:
        s = summarize(_pool(pairer_one, [(means, omit, distractors, steps, s) for s in range(4)]))
        show(f"pairer, {label}, 4 seeds", s)
        out[label] = s
    return out


SECTIONS = {
    "lookup": lookup,
    "bank": bank,
    "change": change,
    "counts": counts,
    "hazard": hazard,
    "pairer": pairer,
}

if __name__ == "__main__":
    what = sys.argv[1]
    names = list(SECTIONS) if what == "all" else [what]
    results = {}
    for name in names:
        t0 = time.time()
        results[name] = SECTIONS[name]()
        print(f"[{name}: {time.time() - t0:.0f}s]", flush=True)
    run = new_run_dir(f"new-units-{what}", 0)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (run / "results.json").write_text(json.dumps({"git": sha, "results": results}, indent=1) + "\n")
    print(run)
