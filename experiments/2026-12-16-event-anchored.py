"""P2 v2: event-anchored forecasts on world v1 (C2's decisive experiment, cut to the CPU budget).

    PYTHONPATH=. <genesis python> experiments/2026-12-16-event-anchored.py <seed> <row> [particles] [first] [last]

Filter rows `first` to `last` of stream s<seed> (default 2,500 to 10,000), and from every origin in the second
half (t >= 5,000) forecast H = 10 and 30 rows ahead. Origins, per box:
  push     the row on which a push on that box acts, if the box is seen there (the filter has seen the jump)
  herald   every herald flash (all boxes; "pushed" says whether a push on that box falls in the window)
  entry    the first hidden row of the box entering the occluder
  rest     40 random rows where the box is still for the whole window
Rows:
  kf       C1's simulator-free Kalman filter (Coulomb slide at the prior mean, wall clamp, reset on surprise)
  nominal  SimFilter, mass 0.2, friction 0.15 fixed
  closed   SimFilter, closed-form parameters from the prior means (C3: 0.21 kg, 0.175)
  actor    closed + PushActor with the world's impulse 0.15, aim 0.3, unannounced rate 1/500
  true     SimFilter, the true parameters (the ceiling for parameters)
Metrics per origin: position error (mm), mean z^2 of the two positions, and mixture NLL of the true position
(nats): the particles as a Gaussian mixture with kernel sd sqrt(3 mm^2 + 5 mm^2), plus a defensive share 1e-3 of
a uniform density over the table, the same for the Kalman row's Gaussian. Output: out/event-s<seed>-<row>.json.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

WORLD = "/mnt/project-files/architecture-reviews/world/streams"
C1 = "/mnt/project-files/architecture-reviews/critiques/C1-checks"
HS = (10, 30)
KERNEL = math.sqrt(0.003**2 + 0.005**2)
DEFENSIVE = 1e-3


def nll(y, xs, ws, sd):
    """-log of the mixture density of y (2,) under particles xs (N, 2) with weights ws and sd per particle."""
    sd = np.broadcast_to(np.asarray(sd, float), (len(xs), 2))
    logk = -0.5 * (((y - xs) / sd) ** 2).sum(1) - np.log(2 * np.pi * sd.prod(1))
    m = logk.max()
    mix = m + np.log((ws * np.exp(logk - m)).sum())
    return float(-np.logaddexp(np.log(1 - DEFENSIVE) + mix, np.log(DEFENSIVE) + np.log(1 / 1.0)))


def origins(w, first, last, rng):
    obs, T = w["obs"], last
    h0 = max(first, (first + last) // 2, 5000)
    out = []
    for t, b in zip(w["push_t"], w["push_box"], strict=True):
        if h0 <= t < T - 31 and not np.isnan(obs[t, 4 * b]):
            out.append(("push", int(t), int(b)))
    for t in w["herald_t"]:
        if h0 <= t < T - 31:
            out += [("herald", int(t), b) for b in range(3)]
    for b in range(3):
        hid = np.isnan(obs[:, 4 * b])
        for t in np.flatnonzero(hid[1:] & ~hid[:-1]) + 1:
            if h0 <= t < T - 31:
                out.append(("entry", int(t), b))
    speed = np.linalg.norm(w["true_box"][:, :, 2:], axis=2)
    cand = [
        (t, b) for t in range(h0, T - 31) for b in range(3) if speed[t : t + 31, b].max() < 1e-3
    ]
    for i in rng.choice(len(cand), min(40, len(cand)), replace=False):
        out.append(("rest", int(cand[i][0]), int(cand[i][1])))
    return out


def run_kf(w, first, last, origin_rows):
    sys.path.insert(0, C1)
    import kf_baseline as K

    obs = w["obs"]
    R = np.diag([0.003**2] * 2 + [0.02**2] * 2)
    Q = np.diag([1e-8, 1e-8, 0.01**2, 0.01**2])
    broad = 2 * float(K.lg(0, 0, 0.25))
    s = [np.nan_to_num(obs[first, 4 * b : 4 * b + 4]) for b in range(3)]
    P = [R.copy() for _ in range(3)]
    res = {}
    by_t = {}
    for o in origin_rows:
        by_t.setdefault(o[1], []).append(o)
    for t in range(first + 1, last):
        for b in range(3):
            s[b], F = K.step(s[b], K.MU0)
            P[b] = F @ P[b] @ F.T + Q
            y = obs[t, 4 * b : 4 * b + 4]
            if np.isnan(y).any():
                continue
            S = P[b] + R
            ll = float(sum(K.lg(y[k], s[b][k], S[k, k]) for k in range(4)))
            if ll < math.log(K.DEFENSIVE) + broad:
                s[b], P[b] = y.copy(), R.copy()
            else:
                G = P[b] @ np.linalg.inv(S)
                s[b] = s[b] + G @ (y - s[b])
                P[b] = (np.eye(4) - G) @ P[b]
        for kind, _, b in by_t.get(t, []):
            z, PP = s[b].copy(), P[b].copy()
            for k in range(1, max(HS) + 1):
                z, F = K.step(z, K.MU0)
                PP = F @ PP @ F.T + Q
                if k in HS:
                    y = w["true_box"][t + k, b, :2]
                    v = np.diag(PP)[:2] + 0.003**2
                    res.setdefault(f"{kind}|{t}|{b}", {})[k] = score_one(
                        y, z[None, :2], np.ones(1), np.sqrt(v), z[:2], v
                    )
    return res


def score_one(y, xs, ws, sd, mean, var):
    e2 = (y - mean) ** 2
    return {
        "err_mm": 1000 * float(np.sqrt(e2.sum())),
        "z2": float((e2 / var).mean()),
        "nll": nll(y, xs, ws, sd),
    }


def run_sim(w, row, n, seed, first, last, origin_rows):
    from basic_units.physics.simfilter import PushActor, SimFilter, Theta

    theta = {
        "nominal": lambda: Theta.fixed(3, 0.2, 0.15),
        "closed": lambda: Theta.closed(3),
        "actor": lambda: Theta.closed(3),
        "true": lambda: Theta.true(w["mass"], w["friction"]),
    }[row]()
    actor = PushActor(impulse=0.15, aim=0.3, base_rate=1 / 500) if row == "actor" else None
    f = SimFilter(3, particles=n, seed=seed, theta=theta, actor=actor)
    obs, res, by_t = w["obs"], {}, {}
    for o in origin_rows:
        by_t.setdefault(o[1], []).append(o)
    for t in range(first, last - 1):
        f.step(obs[t])
        if t in by_t:
            fc = f.forecast(HS)
            for kind, _, b in by_t[t]:
                for h in HS:
                    p = fc[h]
                    y = w["true_box"][t + h, b, :2]
                    res.setdefault(f"{kind}|{t}|{b}", {})[h] = score_one(
                        y, p.particles[b][:, :2], p.weights[b], KERNEL, p.mean[b, :2], p.var[b, :2]
                    )
    extra = {
        "resets": f.resets.tolist(),
        "mass": f.theta.mass[:, 0].tolist(),
        "friction": f.theta.friction[:, 0].tolist(),
    }
    if actor is not None:
        extra |= {
            "follow rate": actor.followed / max(actor.flashes, 1),
            "delay mode": int(np.argmax(actor.delay_counts)),
        }
    return res, extra


def main(seed, row, n=24, first=2500, last=10000):
    w = dict(np.load(f"{WORLD}/s{seed}.npz"))
    rows = origins(w, first, last, np.random.default_rng(seed))
    t0 = time.time()
    if row == "kf":
        res, extra = run_kf(w, first, last, rows), {}
    else:
        res, extra = run_sim(w, row, n, seed, first, last, rows)
    pushed = np.zeros((len(w["obs"]), 3), bool)
    pushed[w["push_t"], w["push_box"]] = True
    for key, v in res.items():
        _, t, b = key.split("|")
        t, b = int(t), int(b)
        for h in HS:
            v[h]["push_in_window"] = bool(pushed[t + 1 : t + h + 1, b].any())
    out = {
        "seed": seed,
        "row": row,
        "particles": n,
        "first": first,
        "last": last,
        "seconds": time.time() - t0,
        "true mass": w["mass"].tolist(),
        "true friction": w["friction"].tolist(),
        **extra,
        "origins": {k: {str(h): v for h, v in d.items()} for k, d in res.items()},
    }
    json.dump(out, open(f"out/event-s{seed}-{row}.json", "w"))
    print(seed, row, f"{out['seconds']:.0f} s", extra)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1], *(int(x) for x in a[2:]))
