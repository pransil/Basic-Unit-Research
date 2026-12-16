"""Joint particle filter vs the plain Kalman baseline on world v2 with a budget of 2 of 5 (round robin).
usage: uv run python experiments/2026-12-16-joint-filter.py <seed> <steps> <particles>   (needs the v2 streams;
regenerate with python -m basic_units.physics.table_world_v2)"""

import json
import os
import sys
import time

import numpy as np

from basic_units.physics import joint_filter as jf
from basic_units.physics import kalman, score
from basic_units.physics import table_world_v2 as v2

s, T, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
w = dict(
    np.load(
        os.environ.get("STREAMS", "/mnt/project-files/architecture-reviews/world/streams-v2")
        + f"/s{s}.npz"
    )
)
w = {k: (v[:T] if hasattr(v, "shape") and v.ndim and len(v) == 20000 else v) for k, v in w.items()}
for k in ("push_t", "collide_t"):
    keep = w[k] < T
    w[k] = w[k][keep]
obs = v2.apply_budget(w, v2.round_robin(T, 5, 2))
seen = ~np.isnan(obs)
t0 = time.time()
r = jf.JointFilter(K, 0, nthread=1).run(w, obs=obs)
el = time.time() - t0
kf = kalman.run(w, obs=obs)
out = {"seed": s, "T": T, "K": K, "s": round(el), "ms/step": round(el / T * 1e3, 2)}
for nm, p in (("pf", r["pred"]), ("kf", kf["pred"])):
    sc = score.score(w, p, seen=seen)
    for key in (
        "pos/all",
        "pos/moving",
        "vel/moving",
        "pos/after_collision",
        "vel/after_collision",
        "yaw/all",
    ):
        out[f"{nm} {key}"] = round(sc[f"{key}/rmse_mm"], 1)
tb = w["true_box"][T // 2 :]
out["pf mu err"] = round(
    float(np.mean(np.abs(np.average(r["friction"], 0, r["weights"]) - w["friction"]))), 3
)
out["kf mu err"] = (
    round(float(np.mean(np.abs(kf["mu"][:5] - w["friction"]))), 3) if len(kf["mu"]) == 5 else None
)
print(json.dumps(out), flush=True)
