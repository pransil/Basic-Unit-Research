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


class Tracker:
    """The filter, one step at a time, so that a reader can choose what to read between predict and update.

    predict() moves every box one step and returns the predicted reading per box; update(b, reading) folds in box
    b's reading. variance() gives the predictive variance of each box's reading (state covariance plus sensor
    noise), for every box, read or not.
    """

    def __init__(self, w, mode: str = "online", q: float = 0.01, q_rest: float | None = None):
        names = [str(n) for n in w["names"]]
        self.nb = len(w["mass"])
        self.rot = "box0_yaw" in names
        sd = np.asarray(w["noise"]) if "noise" in w else None
        sp_, sv_ = (
            (float(sd[0]), float(sd[3]))
            if sd is not None
            else (float(w["noise_pos"]), float(w["noise_vel"]))
        )
        self.sd_rot = (float(sd[2]), float(sd[5])) if self.rot else None
        self.R = np.diag([sp_**2] * 2 + [sv_**2] * 2)
        self.Q = np.diag([1e-8, 1e-8, q**2, q**2])
        # a box at rest stays at rest until something hits it (caught by the surprise reset), so it may get far
        # less process noise; None keeps v1's single q
        self.Q_rest = self.Q if q_rest is None else np.diag([1e-8, 1e-8, q_rest**2, q_rest**2])
        self.broad = -math.log(2 * HALF) * 2 + 2 * float(_lg(0, 0, 0.25))
        self.mode = mode
        self.mu_sum, self.mu_n = np.full(self.nb, MU0 * MU0_WEIGHT), np.full(self.nb, MU0_WEIGHT)
        self.s = [np.zeros(4) for _ in range(self.nb)]
        self.P = [self.R.copy() for _ in range(self.nb)]
        self.ang = [np.zeros(2) for _ in range(self.nb)]
        self.prev = [
            np.full(4, np.nan) for _ in range(self.nb)
        ]  # the last reading, if it was on the step before

    def mu(self, b: int) -> float:
        return MU0 if self.mode == "prior" else float(self.mu_sum[b] / self.mu_n[b])

    def start(self, first: np.ndarray):
        """first: (B, 4) or (B, 6) reading at step 0, NaN where not read."""
        for b in range(self.nb):
            lin = first[b, [0, 1, 3, 4]] if self.rot else first[b]
            self.s[b] = np.nan_to_num(lin).astype(float)
            if self.rot:
                self.ang[b] = np.nan_to_num(first[b, [2, 5]]).astype(float)
            self.prev[b] = lin.astype(float)

    def predict(self) -> np.ndarray:
        """Advance every box one step. Returns the predicted reading, (B, 4) or (B, 6) in the stream's field order."""
        return np.array([self.predict_box(b) for b in range(self.nb)])

    def predict_box(self, b: int) -> np.ndarray:
        """Advance box b one step; returns its predicted reading."""
        self.s[b], F = step(self.s[b], self.mu(b))
        Q = self.Q if np.abs(self.s[b][2:]).max() > 0 else self.Q_rest
        self.P[b] = F @ self.P[b] @ F.T + Q
        if self.rot:
            yaw, wz = self.ang[b]
            self.ang[b] = np.array([(yaw + wz * DT + np.pi / 4) % (np.pi / 2) - np.pi / 4, wz])
            x, y, vx, vy = self.s[b]
            return np.array([x, y, self.ang[b][0], vx, vy, wz])
        return self.s[b].copy()

    def snapshot(self, b: int) -> tuple:
        """Box b's whole filter state, for restore(); boxes are independent, so this is all that b's update touches."""
        return (
            self.s[b].copy(),
            self.P[b].copy(),
            self.ang[b].copy(),
            self.prev[b].copy(),
            float(self.mu_sum[b]),
            float(self.mu_n[b]),
        )

    def restore(self, b: int, snap: tuple) -> None:
        s, P, ang, prev, ms, mn = snap
        self.s[b], self.P[b], self.ang[b], self.prev[b] = (
            s.copy(),
            P.copy(),
            ang.copy(),
            prev.copy(),
        )
        self.mu_sum[b], self.mu_n[b] = ms, mn

    def variance(self) -> np.ndarray:
        """Predictive variance of each box's linear reading (x, y, vx, vy): (B, 4)."""
        return np.array([np.diag(self.P[b] + self.R) for b in range(self.nb)])

    def bits(self, b: int, reading) -> float:
        """Code length of box b's linear reading under the current prediction (call after predict, before update)."""
        o = reading[[0, 1, 3, 4]] if self.rot else reading
        S = self.P[b] + self.R
        ll = float(sum(_lg(o[k], self.s[b][k], S[k, k]) for k in range(4)))
        return -np.logaddexp(
            math.log(1 - DEFENSIVE) + ll, math.log(DEFENSIVE) + self.broad
        ) / math.log(2)

    def skip(self, b: int):
        """Box b was not read this step."""
        self.prev[b] = np.full(4, np.nan)

    def update(self, b: int, reading) -> bool:
        """Fold in box b's reading. Returns True when it was a surprise (the state was reset to the reading)."""
        reading = np.asarray(reading, float)
        if self.rot:
            self.ang[b] = reading[[2, 5]].copy()
            o = reading[[0, 1, 3, 4]]
        else:
            o = reading
        S = self.P[b] + self.R
        ll = float(sum(_lg(o[k], self.s[b][k], S[k, k]) for k in range(4)))
        surprise = ll < math.log(DEFENSIVE) + self.broad
        if surprise:
            self.s[b], self.P[b] = o.copy(), self.R.copy()
        else:
            K = self.P[b] @ np.linalg.inv(S)
            self.s[b] = self.s[b] + K @ (o - self.s[b])
            self.P[b] = (np.eye(4) - K) @ self.P[b]
        prev_o = self.prev[b]
        if (
            self.mode == "online" and not np.isnan(prev_o).any()
        ):  # closed-form friction from speed lost while sliding
            v0, v1 = np.linalg.norm(prev_o[2:]), np.linalg.norm(o[2:])
            if v0 > 0.15 and v1 > 0.05 and np.abs(o[:2]).max() < 0.38 and v0 - v1 < 0.1:
                self.mu_sum[b] += (v0 - v1) / (G * DT)
                self.mu_n[b] += 1
        self.prev[b] = o.copy()
        return surprise


def box_columns(w) -> np.ndarray:
    """(B, F) column of each box field in the stream."""
    names = [str(n) for n in w["names"]]
    fields = ("x", "y", "yaw", "vx", "vy", "wz") if "box0_yaw" in names else ("x", "y", "vx", "vy")
    return np.array([[names.index(f"box{b}_{k}") for k in fields] for b in range(len(w["mass"]))])


def run(
    w,
    obs: np.ndarray | None = None,
    mode: str = "online",
    q: float = 0.01,
    q_rest: float | None = None,
) -> dict:
    """Filter a stream. obs: what the learner saw (default w["obs"]; pass apply_budget's output on world v2)."""
    obs = w["obs"] if obs is None else obs
    cols = box_columns(w)
    f = Tracker(w, mode, q, q_rest)
    f.start(obs[0][cols])
    T = len(obs)
    pred = np.full(obs.shape, np.nan, np.float32)
    bits = np.full((T, f.nb), np.nan)
    for t in range(1, T):
        pred[t - 1, cols.ravel()] = f.predict().ravel()
        row = obs[t][cols]
        for b in range(f.nb):
            if np.isnan(row[b]).any():
                f.skip(b)
                if f.rot and not np.isnan(row[b, [2, 5]]).any():
                    f.ang[b] = row[b, [2, 5]].astype(float)
                continue
            bits[t, b] = f.bits(b, row[b])
            f.update(b, row[b])
    return dict(pred=pred, bits=bits, mu=np.array([f.mu(b) for b in range(f.nb)]))
