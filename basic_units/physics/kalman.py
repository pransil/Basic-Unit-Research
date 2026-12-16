"""A plain Kalman baseline for the table worlds: each box slides under Coulomb friction, with no simulator.

Ported from C1's check (architecture reviews, critiques/C1-checks/kf_baseline.py), which beat the simulator-based
particle filters of the first round in bits. Per box, state (x, y, vx, vy):

- predict: speed falls by mu * g * dt (and stops at 0), position moves by the mean of the two speeds, and a box
  that reaches the wall (centre limit LIM) stops there and bounces back at half speed;
- update: an ordinary Kalman update when the reading fits; when it is too surprising (a push, a collision, a box
  coming out of the occluder), the state is reset to the reading;
- friction: mode "online" (default) estimates each box's mu in closed form from the speed it loses per step while
  sliding freely, starting at the prior mean 0.175 with a weight of 20 steps; mode "prior" keeps the prior mean.

No actor model: pushes are not predicted, only caught. On world v2, yaw is carried forward by the last read spin
(yaw + wz * dt, modulo a quarter turn) and spin is held; that is all this baseline does for rotation.

pred[t] predicts obs[t + 1] for every box, read or not, as `score.score` expects. bits[t, b] is the code length
of box b's reading at t under the predictive density (positions and velocities, diagonal Gaussian, with a 1e-3
share of a broad density), NaN where nothing was read.
"""

from __future__ import annotations

import math

import numpy as np

G, DT = 9.81, 0.01
LIM = 0.45  # box centre limit: inner wall face 0.48 minus half-size 0.03
MU0, MU0_WEIGHT = (
    0.175,
    20.0,
)  # prior mean of friction (uniform 0.05 to 0.3) and its weight in steps
DEFENSIVE, HALF = 1e-3, 0.5


def step(s: np.ndarray, mu: float):
    """One world step of a sliding box. Returns the new state and the Jacobian used for the covariance."""
    x, v = s[:2].copy(), s[2:].copy()
    sp = float(np.linalg.norm(v))
    dec = mu * G * DT
    vn = v * max(0.0, 1 - dec / sp) if sp > 1e-9 else v * 0
    x = x + DT * 0.5 * (v + vn)
    for k in range(2):
        if abs(x[k]) > LIM:
            x[k] = math.copysign(LIM, x[k])
            vn[k] = -0.5 * vn[k]
    a = float(np.linalg.norm(vn) / sp) if sp > 1e-9 else 0.0
    F = np.eye(4)
    F[0, 2] = F[1, 3] = DT * 0.5 * (1 + a)
    F[2, 2] = F[3, 3] = a
    return np.concatenate([x, vn]), F


def _lg(x, mu, var):
    return -0.5 * (x - mu) ** 2 / var - 0.5 * np.log(2 * np.pi * var)


def run(w, obs: np.ndarray | None = None, mode: str = "online", q: float = 0.01) -> dict:
    """Filter a stream. obs: what the learner saw (default w["obs"]; pass apply_budget's output on world v2)."""
    obs = w["obs"] if obs is None else obs
    names = [str(n) for n in w["names"]]
    nb = len(w["mass"])
    col = {n: i for i, n in enumerate(names)}
    lin = [[col[f"box{b}_{k}"] for k in ("x", "y", "vx", "vy")] for b in range(nb)]
    rot = (
        [[col[f"box{b}_yaw"], col[f"box{b}_wz"]] for b in range(nb)] if "box0_yaw" in col else None
    )
    sd = np.asarray(w["noise"]) if "noise" in w else None
    sp_, sv_ = (
        (float(sd[0]), float(sd[3]))
        if sd is not None
        else (float(w["noise_pos"]), float(w["noise_vel"]))
    )
    R = np.diag([sp_**2] * 2 + [sv_**2] * 2)
    Q = np.diag([1e-8, 1e-8, q**2, q**2])
    broad = -math.log(2 * HALF) * 2 + 2 * float(_lg(0, 0, 0.25))
    T = len(obs)
    s = [np.nan_to_num(obs[0, lin[b]]) for b in range(nb)]
    P = [R.copy() for _ in range(nb)]
    ang = [np.nan_to_num(obs[0, rot[b]]) for b in range(nb)] if rot else None
    mu_sum, mu_n = np.full(nb, MU0 * MU0_WEIGHT), np.full(nb, MU0_WEIGHT)

    def mu(b):
        return MU0 if mode == "prior" else mu_sum[b] / mu_n[b]

    pred = np.full(obs.shape, np.nan, np.float32)
    bits = np.full((T, nb), np.nan)
    for t in range(1, T):
        for b in range(nb):
            prev_o = obs[t - 1, lin[b]]
            s[b], F = step(s[b], mu(b))
            P[b] = F @ P[b] @ F.T + Q
            pred[t - 1, lin[b]] = s[b]
            if rot:
                yaw, wz = ang[b]
                pred[t - 1, rot[b]] = [(yaw + wz * DT + np.pi / 4) % (np.pi / 2) - np.pi / 4, wz]
                o_rot = obs[t, rot[b]]
                ang[b] = (
                    o_rot.copy() if not np.isnan(o_rot).any() else pred[t - 1, rot[b]].astype(float)
                )
            o = obs[t, lin[b]]
            if np.isnan(o).any():
                continue
            S = P[b] + R
            ll = float(sum(_lg(o[k], s[b][k], S[k, k]) for k in range(4)))
            bits[t, b] = -np.logaddexp(
                math.log(1 - DEFENSIVE) + ll, math.log(DEFENSIVE) + broad
            ) / math.log(2)
            if ll < math.log(DEFENSIVE) + broad:  # surprise: take the reading
                s[b], P[b] = o.astype(float).copy(), R.copy()
            else:
                K = P[b] @ np.linalg.inv(S)
                s[b] = s[b] + K @ (o - s[b])
                P[b] = (np.eye(4) - K) @ P[b]
            if (
                mode == "online" and not np.isnan(prev_o).any()
            ):  # closed-form friction from speed lost while sliding
                v0, v1 = np.linalg.norm(prev_o[2:]), np.linalg.norm(o[2:])
                if v0 > 0.15 and v1 > 0.05 and np.abs(o[:2]).max() < 0.38 and v0 - v1 < 0.1:
                    mu_sum[b] += (v0 - v1) / (G * DT)
                    mu_n[b] += 1
    return dict(pred=pred, bits=bits, mu=np.array([mu(b) for b in range(nb)]))
