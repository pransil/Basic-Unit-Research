"""Shared scorer for table_world streams, version 2. pred[t] predicts obs[t + 1]; NaN in pred = missing.

Per group (box positions, box velocities), pooled over the group's columns and over values seen at t + 1:
  rmse_mm      root mean squared error, mm (positions) or mm/s (velocities). Sensor noise alone gives
               3 mm and 20 mm/s: that is the floor of an oracle that knows the true state, parameters
               and actions.
  vs_persist   MSE over the MSE of persistence (carry the last seen value), on the same values. Below 1
               beats persistence.
for: all steps, steps right after a push (the push acts on t + 1), and values seen at t + 1 but not at t
(coming out of the occluder; often empty in the second half, when boxes rest).
Version 0 divided by each column's variance, which blew up when a box barely moved (found by P1).

    uv run python -m basic_units.physics.score world.npz pred.npy [--from 0.5]   # score the second half by default
"""

from __future__ import annotations

import argparse

import numpy as np


def score(w, pred: np.ndarray, start: float = 0.5) -> dict:
    obs, names = w["obs"], [str(n) for n in w["names"]]
    T = len(obs)
    t0 = int(start * T)
    tgt, p = obs[t0 + 1 :], pred[t0 : T - 1]
    pushed = np.zeros(T, bool)
    pushed[w["push_t"]] = True
    after = pushed[t0 + 1 :]
    blind = np.isnan(obs[t0 : T - 1])  # not seen when the prediction was made
    last = obs.copy()
    for t in range(1, T):
        m = np.isnan(last[t])
        last[t, m] = last[t - 1, m]
    base = last[t0 : T - 1]
    out = {}
    for group, keys in {"pos": ("x", "y"), "vel": ("vx", "vy")}.items():
        cols = [i for i, n in enumerate(names) if n.startswith("box") and n.split("_")[1] in keys]
        masks = {"all": np.ones_like(after), "after_push": after}
        for label in ("all", "after_push", "out_of_occluder"):
            sq, sq0 = [], []
            for c in cols:
                ok = ~np.isnan(tgt[:, c]) & ~np.isnan(p[:, c]) & ~np.isnan(base[:, c])
                ok &= blind[:, c] if label == "out_of_occluder" else masks[label]
                sq.append((tgt[ok, c] - p[ok, c]) ** 2)
                sq0.append((tgt[ok, c] - base[ok, c]) ** 2)
            sq, sq0 = np.concatenate(sq), np.concatenate(sq0)
            n = len(sq)
            out[f"{group}/{label}/rmse_mm"] = 1000 * float(sq.mean()) ** 0.5 if n else float("nan")
            out[f"{group}/{label}/vs_persist"] = (
                float(sq.mean() / sq0.mean()) if n else float("nan")
            )
            out[f"{group}/{label}/n"] = n
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    (
        ap.add_argument("world"),
        ap.add_argument("pred"),
        ap.add_argument("--from", dest="start", type=float, default=0.5),
    )
    a = ap.parse_args()
    for k, v in score(np.load(a.world), np.load(a.pred), a.start).items():
        print(f"{k:32s} {v:10.4g}")
