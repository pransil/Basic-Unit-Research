"""Shared scorer for table_world streams, version 3 (v2 worlds: yaw, spin, collisions, a sensing budget). pred[t] predicts obs[t + 1]; NaN in pred = missing.

Per group (box positions, box velocities), pooled over the group's columns and over values seen at t + 1:
  rmse_mm      root mean squared error, mm (positions) or mm/s (velocities). Sensor noise alone gives
               3 mm and 20 mm/s: that is the floor of an oracle that knows the true state, parameters
               and actions.
  vs_persist   MSE over the MSE of persistence (carry the last seen value), on the same values. Below 1
               beats persistence.
for: all steps, steps right after a push (the push acts on t + 1), and values seen at t + 1 but not at t
(coming out of the occluder; often empty in the second half, when boxes rest).
Version 3: groups yaw (mrad, compared modulo a quarter turn) and spin (mrad/s) when the world has them; masks
after_collision (world v2), moving (the box's true speed at t + 1 is over 5 cm/s) and unread (readable at t, but not read by the learner: pass `seen`). With `seen`,
persistence carries the last value the learner read. "_mm" keys are milli-units: mm, mm/s, mrad, mrad/s.
Version 0 divided by each column's variance, which blew up when a box barely moved (found by P1).

    uv run python -m basic_units.physics.score world.npz pred.npy [--from 0.5]   # score the second half by default
"""

from __future__ import annotations

import argparse

import numpy as np

MOVING = 0.05  # m/s
GROUPS = {"pos": ("x", "y"), "vel": ("vx", "vy"), "yaw": ("yaw",), "spin": ("wz",)}


def _err(group: str, a, b):
    d = a - b
    if group == "yaw":  # a cube's yaw is read modulo a quarter turn: take the short way round
        d = (d + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return d


def score(w, pred: np.ndarray, start: float = 0.5, seen: np.ndarray | None = None) -> dict:
    """seen: (T, D) bool, what the learner read (world v2's sensing budget); default, everything not NaN."""
    obs, names = w["obs"], [str(n) for n in w["names"]]
    T = len(obs)
    t0 = int(start * T)
    tgt, p = obs[t0 + 1 :], pred[t0 : T - 1]
    if seen is None:
        seen = ~np.isnan(obs)
    learner = np.where(seen, obs, np.nan)
    marks = {}
    for label, key in (("after_push", "push_t"), ("after_collision", "collide_t")):
        if key in w:
            hit = np.zeros(T, bool)
            hit[np.asarray(w[key], int)] = True
            marks[label] = hit[t0 + 1 :]
    if (
        "true_box" in w
    ):  # the target's box moves faster than MOVING m/s (per box, so per column below)
        tb = np.asarray(w["true_box"])
        vel = tb[:, :, 3:5] if tb.shape[2] == 6 else tb[:, :, 2:4]
        moving_box = np.linalg.norm(vel, axis=2)[t0 + 1 :] > MOVING
    occluded = np.isnan(obs[t0 : T - 1])  # nobody could read it when the prediction was made
    unread = ~occluded & ~seen[t0 : T - 1]  # readable, but the learner chose not to
    last = learner.copy()
    for t in range(1, T):
        m = np.isnan(last[t])
        last[t, m] = last[t - 1, m]
    base = last[t0 : T - 1]
    out = {}
    for group, keys in GROUPS.items():
        cols = [i for i, n in enumerate(names) if n.startswith("box") and n.split("_")[1] in keys]
        if not cols:
            continue
        box_of = [int(names[c].split("_")[0][3:]) for c in cols]
        labels = (
            "all",
            *marks,
            *(("moving",) if "true_box" in w else ()),
            "out_of_occluder",
            "unread",
        )
        for label in labels:
            sq, sq0 = [], []
            for c, b in zip(cols, box_of, strict=True):
                ok = ~np.isnan(tgt[:, c]) & ~np.isnan(p[:, c]) & ~np.isnan(base[:, c])
                if label == "out_of_occluder":
                    ok &= occluded[:, c]
                elif label == "unread":
                    ok &= unread[:, c]
                elif label == "moving":
                    ok &= moving_box[:, b]
                elif label != "all":
                    ok &= marks[label]
                sq.append(_err(group, tgt[ok, c], p[ok, c]) ** 2)
                sq0.append(_err(group, tgt[ok, c], base[ok, c]) ** 2)
            sq, sq0 = np.concatenate(sq), np.concatenate(sq0)
            n = len(sq)
            out[f"{group}/{label}/rmse_mm"] = 1000 * float(sq.mean()) ** 0.5 if n else float("nan")
            out[f"{group}/{label}/vs_persist"] = (
                float(sq.mean() / sq0.mean()) if n and sq0.mean() > 0 else float("nan")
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
