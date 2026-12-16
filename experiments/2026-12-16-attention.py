"""Attention experiment (pre-registered in 2026-12-16-attention.md): readers on world v2 under a budget of 2 of 5.

    uv run python experiments/2026-12-16-attention.py <seed> <reader> [--backend kalman|joint] [--set k=v ...]
    readers: round_robin, random, variance, learned, hindsight

Prints one JSON line. Streams: $STREAMS (default: the shared project files), s<seed>.npz from table_world_v2.
"""

import argparse
import json
import os
import time

import numpy as np

from basic_units.physics import attention as at
from basic_units.physics import score

STREAMS = os.environ.get("STREAMS", "/mnt/project-files/architecture-reviews/world/streams-v2")


def make_reader(name, w, seed, **kw):
    return {
        "round_robin": lambda: at.RoundRobin(),
        "random": lambda: at.RandomReader(seed),
        "variance": lambda: at.VarianceReader(),
        "learned": lambda: at.LearnedReader(seed=seed, **kw),
        "lookahead": lambda: at.Lookahead(),
        "stalest_readable": lambda: at.StalestReadable(),
        "pusher_near": lambda: at.PusherNear(**kw),
        "hindsight": lambda: at.Hindsight(
            w["true_box"], ~np.isnan(w["obs"][:, at.kalman.box_columns(w)[:, 0]])
        ),
    }[name]()


def after_push_mask(w, T, within=10):
    m = np.zeros((T, len(w["mass"])), bool)
    for t, b in zip(w["push_t"], w["push_box"], strict=True):
        m[t : min(T, t + within), b] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("reader")
    ap.add_argument("--backend", default="kalman")
    ap.add_argument("--particles", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    kw = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    w = dict(np.load(f"{STREAMS}/s{a.seed}.npz"))
    T = a.steps
    w = {
        k: (v[:T] if hasattr(v, "shape") and v.ndim and len(v) == 20000 else v)
        for k, v in w.items()
    }
    for k in ("push_t", "collide_t"):
        keep = w[k] < T
        w[k] = w[k][keep]
        if k == "push_t":
            w["push_box"] = w["push_box"][keep]
    t0 = time.time()
    r = at.run(
        w,
        make_reader(a.reader, w, a.seed, **kw),
        backend=a.backend,
        n_particles=a.particles,
        nthread=1,
    )
    seconds = time.time() - t0
    seen = np.zeros_like(w["obs"], bool)
    cols = at.kalman.box_columns(w)
    for b in range(len(cols)):
        seen[:, cols[b]] = r["chosen"][:, b : b + 1]
    other = [i for i in range(w["obs"].shape[1]) if i not in set(cols.ravel())]
    seen[:, other] = True
    seen &= ~np.isnan(w["obs"])
    sc = score.score(w, r["pred"], seen=seen)
    h = T // 2
    tb = w["true_box"]
    ap_mask = after_push_mask(w, T)
    err = np.full((T, len(cols)), np.nan)
    err[:-1] = np.linalg.norm(r["pred"][:-1][:, cols[:, :2]] - tb[1:, :, :2], axis=2)
    readable = np.zeros((T, len(cols)), bool)
    readable[:-1] = ~np.isnan(w["obs"][1:][:, cols[:, 0]])  # box readable at t + 1
    ap_mask &= readable
    steps_to_read = []
    for t, b in zip(w["push_t"], w["push_box"], strict=True):
        if t >= h:
            hit = np.flatnonzero(r["chosen"][t:, b] & ~np.isnan(w["obs"][t:, cols[b, 0]]))
            steps_to_read.append(hit[0] if len(hit) else T - t)
    out = dict(
        seed=a.seed,
        reader=a.reader,
        backend=a.backend,
        set=kw,
        steps=T,
        seconds=round(seconds),
        bits=round(at.bits_per_box_step(w, r["pred"], r["var"]), 3),
        pos_all=round(sc["pos/all/rmse_mm"], 2),
        pos_moving=round(sc["pos/moving/rmse_mm"], 2),
        vel_moving=round(sc["vel/moving/rmse_mm"], 1),
        pos_after_push_10=round(1000 * float(np.sqrt(np.nanmean(err[h:][ap_mask[h:]] ** 2))), 2),
        steps_push_to_read=round(float(np.mean(steps_to_read)), 2),
        after_push_box_steps=int(ap_mask[h:].sum()),
        pushes=int((w["push_t"] >= h).sum()),
        collisions=int((w["collide_t"] >= h).sum()),
    )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
