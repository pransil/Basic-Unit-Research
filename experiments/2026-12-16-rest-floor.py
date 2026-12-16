"""P2 v2: C1-review-2 section 3's rest check on SimFilter (same bits, same rest split as C1's v2_rest_floor.py).

    PYTHONPATH=. <genesis python> experiments/2026-12-16-rest-floor.py <seed> <row> [particles] [jitter] [rough] [bias] [tag]

Filter rows 0 to 6,000 of stream s<seed>; bits of row t + 1 = -log2 of Prediction.log_density (sensor-sd kernel on
x, y, vx, vy, defensive share 1e-3 of the broad density, as P1's and C1's bits). Rest = true speed < 1 mm/s on this
and the previous row; second half only. Compares with C1's Kalman bits from P1-pilot/v2-out/s<seed>-kalman.npz.
Gate (overseer, from C1): rest bits within 0.5 bit of the Kalman's, under 0.5% of rest box-steps at the floor (> 0).
Output: out/rest-s<seed>-<row>.json and .npz (bits).
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from basic_units.physics.simfilter import PushActor, SimFilter, Theta

A = "/mnt/project-files/architecture-reviews"
seed, row = int(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
jitter = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
rough = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0005
bias = (
    float(sys.argv[6]) if len(sys.argv) > 6 else 25.0
)  # 1e9 turns the persistent-bias rule off (the old filter)
tag = sys.argv[7] if len(sys.argv) > 7 else row
T = 6000
w = np.load(f"{A}/world/streams/s{seed}.npz")
obs = w["obs"]
theta = {
    "nominal": lambda: Theta.fixed(3, 0.2, 0.15),
    "closed": lambda: Theta.closed(3),
    "actor": lambda: Theta.closed(3),
}[row]()
actor = PushActor(impulse=0.15, aim=0.3, base_rate=1 / 500) if row == "actor" else None
f = SimFilter(
    3, particles=n, seed=seed, theta=theta, actor=actor, jitter=jitter, rough=rough, bias=bias
)
bits = np.full((T, 3), np.nan)
t0 = time.time()
for t in range(T - 1):
    p = f.step(obs[t])
    bits[t + 1] = -p.log_density(obs[t + 1]) / math.log(2)
rest = np.linalg.norm(w["true_box"][:T, :, 2:], axis=2) < 1e-3
rest[1:] &= rest[:-1]
kf = np.load(f"{A}/proposals/P1-pilot/v2-out/s{seed}-kalman.npz")["bits"][:T]
out = {
    "seed": seed,
    "row": row,
    "particles": n,
    "jitter": jitter,
    "rough": rough,
    "bias": bias,
    "seconds": time.time() - t0,
    "resets": f.resets.tolist(),
}
for name, B in (("simfilter", bits), ("kalman", kf)):
    x = B[T // 2 :][rest[T // 2 :]]
    x = x[~np.isnan(x)]
    runs = []
    for b in range(3):
        best = c = 0
        for v in (B[T // 2 :, b] > 0) & rest[T // 2 :, b]:
            c = c + 1 if v else 0
            best = max(best, c)
        runs.append(best)
    m = B[T // 2 :][~rest[T // 2 :]]
    out[name] = {
        "rest bits": float(x.mean()),
        "share at floor": float((x > 0).mean()),
        "longest floor run": runs,
        "moving bits": float(np.nanmean(m)),
        "all bits": float(np.nanmean(B[T // 2 :])),
    }
out["gate: within 0.5 bit"] = out["simfilter"]["rest bits"] - out["kalman"]["rest bits"] <= 0.5
out["gate: under 0.5% at floor"] = out["simfilter"]["share at floor"] < 0.005
print(json.dumps(out))
json.dump(out, open(f"out/rest-s{seed}-{tag}.json", "w"), indent=1)
np.savez_compressed(f"out/rest-s{seed}-{tag}.npz", bits=bits)
